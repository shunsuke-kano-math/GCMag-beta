from contextlib import ExitStack
from tempfile import TemporaryDirectory
from gcmag_shared_scores import MATCH_COLUMNS, real_matches

import argparse
import csv
import json
import os
import pickle
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    DEBUG,
    INFINITY_ALLOW,
    LABEL_PATH,
    MATCHING_RANKINGS_DIR,
    OT_BIGM_FACTOR,
    OT_DISTANCE_DIR,
    OT_DISTANCE_OUTPUT_FILENAME,
    OT_DISTANCE_TIMESTAMP_PREFIX,
    OT_GAMMA_THRESHOLD,
    OT_LABEL_LAMBDA,
    OT_MATCHING_RANKINGS_FILENAME,
    OT_NUM_ITERMAX,
    OT_PAIRWISE_DISTANCES_FILENAME,
    OT_RANK_BY,
    OT_TOP_K_MATCHES,
    PERSISTENCE_DIAGRAM_DIR,
    REACHABILITY_MATRIX_DIR,
    REACHABILITY_OUTPUT_OFFSET,
    SIMILARITY_MATRIX_DIR,
    SIMILARITY_MATRIX_PATH,
)
from gcmag_parallel import iter_parallel, resolve_n_jobs
from gcmag_similarity import PairwiseSimilarities, find_shared_similarity, load_similarity_matrix

try:
    import ot

    POT_AVAILABLE = True
except ImportError:
    POT_AVAILABLE = False
    print("POT library not found. Install with: pip install POT")


def load_persistence_diagrams(data_directory=PERSISTENCE_DIAGRAM_DIR, return_graph_metadata=False,
                              infinity_allow=INFINITY_ALLOW):
    latest_file_path = os.path.join(data_directory, "latest_persistence_diagram.pkl")

    with open(latest_file_path, "rb") as file:
        loaded_data = pickle.load(file)

    if infinity_allow and "pdss_all" not in loaded_data:
        raise ValueError("Infinite bars are not cached; rerun step 04 before using infinity_allow=True")
    persistence_diagrams_by_csv = loaded_data["pdss_all" if infinity_allow else "pdss"]
    print(f"Loaded: {len(persistence_diagrams_by_csv)} persistence diagrams")
    if return_graph_metadata:
        graphs = loaded_data.get('graphs')
        if graphs is None or len(graphs) != len(persistence_diagrams_by_csv):
            raise ValueError('Missing graph identity metadata; rerun steps 03 and 04')
        return persistence_diagrams_by_csv, graphs
    return persistence_diagrams_by_csv


def load_target_labels(label_file_path=LABEL_PATH):
    label_path = Path(label_file_path)
    if not label_path.exists():
        print(f"Label file not found; reading similarity matrix by position: {label_path}")
        return None

    with label_path.open("r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def load_reachability_matrix(matrix_index, directory=REACHABILITY_MATRIX_DIR):
    # A fallback to the unshifted name can select a DIFFERENT graph's matrix.
    path = Path(directory) / f"reachprob_{matrix_index + REACHABILITY_OUTPUT_OFFSET}.csv"
    if path.exists():
        return np.loadtxt(path, delimiter=",")

    if DEBUG:
        print(f"Reachability matrix not found for index {matrix_index}; using confidence=1.")
    return None


def get_confidence_from_label(label, reachability_matrix, eps=1e-12):
    if reachability_matrix is None:
        return 1.0

    source, target = int(label[0]), int(label[1])
    confidence = float(reachability_matrix[source, target])
    return float(np.clip(confidence, eps, 1.0))


def attach_reachability_confidence(persistence_diagram, reachability_matrix):
    enriched = []
    for item in persistence_diagram:
        interval, label = item[0], item[1]
        base_weight = float(item[2]) if len(item) > 2 else 1.0
        confidence = get_confidence_from_label(label, reachability_matrix)
        enriched.append([interval, label, base_weight, confidence])
    return enriched


class DiagramArrays:
    """Column arrays of one confidence-enriched diagram, built once per diagram.

    Entries are ``[interval, label, base_weight, confidence]`` lists. The
    arrays make the per-pair cost matrix a few numpy broadcasts instead of a
    Python loop over all point pairs. Original times are kept for rankings;
    only cost coordinates are exponentiated when infinity_allow is True.
    """

    __slots__ = ("size", "births", "deaths", "sources", "targets", "base_weights", "confidences",
                 "weights", "half_life_sq", "infinity_allow", "cost_births", "cost_deaths")

    def __init__(self, persistence_diagram, infinity_allow=INFINITY_ALLOW):
        self.infinity_allow = bool(infinity_allow)
        # Finite-only mode discards essential bars before preparing coordinates.
        persistence_diagram = [item for item in persistence_diagram
                               if self.infinity_allow or float(item[0][1]) != np.inf]
        n = self.size = len(persistence_diagram)
        self.births = np.fromiter((float(item[0][0]) for item in persistence_diagram), dtype=float, count=n)
        self.deaths = np.fromiter((float(item[0][1]) for item in persistence_diagram), dtype=float, count=n)
        self.sources = np.fromiter((int(item[1][0]) for item in persistence_diagram), dtype=np.intp, count=n)
        self.targets = np.fromiter((int(item[1][1]) for item in persistence_diagram), dtype=np.intp, count=n)
        self.base_weights = np.fromiter((float(item[2]) for item in persistence_diagram), dtype=float, count=n)
        self.confidences = np.fromiter((float(item[3]) for item in persistence_diagram), dtype=float, count=n)
        self.weights = self.base_weights * self.confidences  # unnormalized masses
        if not (np.all(np.isfinite(self.births))
                and np.all(np.isfinite(self.deaths) | np.isposinf(self.deaths))
                and np.all(self.deaths >= self.births)):
            raise ValueError("Intervals require finite birth <= death, with only +infinity allowed for death")
        self.cost_births, self.cost_deaths = self.births, self.deaths
        try:
            with np.errstate(over="raise", invalid="raise"):
                if self.infinity_allow:
                    self.cost_births = np.exp(-self.births)
                    self.cost_deaths = np.exp(-self.deaths)  # exp(-inf) = 0
                self.half_life_sq = ((self.cost_deaths - self.cost_births) ** 2) / 2.0
        except FloatingPointError as error:
            raise ValueError("OT coordinates overflow; check the input length/effect scale") from error
        if not (np.all(np.isfinite(self.weights)) and np.all(self.weights >= 0)):
            raise ValueError("Point masses must be finite and nonnegative")

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        """The original ``[interval, label, base_weight, confidence]`` entry."""
        return [[float(self.births[index]), float(self.deaths[index])],
                (int(self.sources[index]), int(self.targets[index])),
                float(self.base_weights[index]), float(self.confidences[index])]

    def diagonal_costs_sq(self, floor_sq):
        """Same values as :func:`diagonal_costs_sq`, without the Python loop."""
        floor_sq = float(max(floor_sq, 1e-12))
        return np.maximum(self.half_life_sq, floor_sq) * self.confidences


def label_cost_sq_matrix(similarity_matrix, eps=1e-12):
    """``(-log(clip(|S|, eps, 1)))**2``, the per-vertex-pair label cost."""
    return (-np.log(np.clip(np.abs(np.asarray(similarity_matrix, dtype=float)), eps, 1.0))) ** 2


def as_diagram_arrays(persistence_diagram, infinity_allow=None):
    if isinstance(persistence_diagram, DiagramArrays):
        if infinity_allow is not None and persistence_diagram.infinity_allow != bool(infinity_allow):
            raise ValueError("Prepared diagram mode differs from infinity_allow; rebuild from original entries")
        return persistence_diagram
    mode = INFINITY_ALLOW if infinity_allow is None else bool(infinity_allow)
    return DiagramArrays(persistence_diagram, infinity_allow=mode)


def validate_label_lambda(value):
    """Return a finite positive label-cost multiplier."""
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("label_lambda must be finite and positive")
    return value


def make_cost_matrix_sq_from_arrays(arrays_1, arrays_2, label_cost_sq, label_lambda=OT_LABEL_LAMBDA):
    """Squared ground cost between all point pairs of two diagrams (vectorized)."""
    if arrays_1.infinity_allow != arrays_2.infinity_allow:
        raise ValueError("Cannot mix length-coordinate and effect-coordinate diagrams")
    label_lambda = validate_label_lambda(label_lambda)
    interval_sq = (arrays_1.cost_births[:, None] - arrays_2.cost_births[None, :]) ** 2 \
        + (arrays_1.cost_deaths[:, None] - arrays_2.cost_deaths[None, :]) ** 2
    label_sq = label_cost_sq[arrays_1.sources[:, None], arrays_2.sources[None, :]] \
        + label_cost_sq[arrays_1.targets[:, None], arrays_2.targets[None, :]]
    return interval_sq + label_lambda * label_sq


def make_cost_matrix_sq(persistence_diagram_1, persistence_diagram_2, similarity_matrix, eps=1e-12,
                        infinity_allow=None, label_lambda=OT_LABEL_LAMBDA):
    """Ground costs in the configured coordinate mode, including endpoint label costs."""
    return make_cost_matrix_sq_from_arrays(
        as_diagram_arrays(persistence_diagram_1, infinity_allow),
        as_diagram_arrays(persistence_diagram_2, infinity_allow),
        label_cost_sq_matrix(similarity_matrix, eps),
        label_lambda=label_lambda,
    )


def calculate_weights(persistence_diagram):
    """Return base_weight * confidence without total-mass normalization."""
    if isinstance(persistence_diagram, DiagramArrays):
        return persistence_diagram.weights
    base_weights = np.array([float(item[2]) for item in persistence_diagram], dtype=float)
    confidences = np.array([float(item[3]) for item in persistence_diagram], dtype=float)
    return base_weights * confidences


def diagonal_costs_sq(persistence_diagram, floor_sq, infinity_allow=None):
    return as_diagram_arrays(persistence_diagram, infinity_allow).diagonal_costs_sq(floor_sq)


def _with_log(*values, return_log):
    return values if return_log else values[:-1]


def OT_distance_with_diag_and_conf_return_plan(
    persistence_diagram_1,
    persistence_diagram_2,
    similarity_matrix,
    bigM_factor=OT_BIGM_FACTOR,
    label_cost_sq=None,
    num_itermax=OT_NUM_ITERMAX,
    return_log=False,
    infinity_allow=None,
    label_lambda=OT_LABEL_LAMBDA,
):
    """OT distance between two diagrams with diagonal projection and confidence.

    The transport problem is the standard augmented one: every point may be
    matched to a point of the other diagram or projected onto the diagonal.
    Earlier versions encoded this as an ``(n1+n2) x (n1+n2)`` problem whose
    off-diagonal projection entries carried a big-M penalty. Here the diagonal
    is a single extra node on each side (``(n1+1) x (n2+1)``), which has the
    same optimum: the big-M entries were never used, and one node with the
    total mass absorbs any amount of projection. The ``_ext`` return values
    refer to this compact problem; ``gamma_ext[:n1, :n2]`` is still the
    real-to-real block. ``bigM_factor`` is accepted for compatibility.

    infinity_allow=True uses (exp(-birth), exp(-death)) for ALL coordinate
    and deletion costs, with exp(-inf)=0. False excludes infinite bars and
    uses length coordinates. None inherits prepared arrays or uses
    config.INFINITY_ALLOW for lists. Label and confidence/floor rules are unchanged.
    label_lambda multiplies the squared label term only. The optional
    label_cost_sq cache contains the unscaled per-vertex costs; the deletion
    floor is recomputed from the resulting combined point costs.
    Effect coordinates emphasize absolute effect differences; they do not
    make near-diagonal features negligible or prove graph-level stability.

    Masses are ``base_weight * confidence`` without normalization and the
    squared distance is the full transport objective (no division by two).

    Returns ``(distance, gamma_ext, cost_xy_sq, cost_ext, weights_1_ext,
    weights_2_ext)``; with ``return_log=True`` a seventh element says whether
    the solver stopped at ``num_itermax`` before reaching optimality.
    """
    label_lambda = validate_label_lambda(label_lambda)
    arrays_1 = as_diagram_arrays(persistence_diagram_1, infinity_allow)
    arrays_2 = as_diagram_arrays(persistence_diagram_2, infinity_allow)
    if arrays_1.infinity_allow != arrays_2.infinity_allow:
        raise ValueError("Cannot mix length-coordinate and effect-coordinate diagrams")
    n1, n2 = len(arrays_1), len(arrays_2)

    if n1 == 0 and n2 == 0:
        return _with_log(0.0, None, None, None, None, None, False, return_log=return_log)

    if n1 == 0 or n2 == 0:
        nonempty = arrays_1 if n1 else arrays_2
        OT_sq = float(np.sum(nonempty.weights * nonempty.diagonal_costs_sq(floor_sq=1.0)))
        return _with_log(float(np.sqrt(max(OT_sq, 0.0))), None, None, None, None, None, False, return_log=return_log)

    if label_cost_sq is None:
        label_cost_sq = label_cost_sq_matrix(similarity_matrix)
    cost_xy_sq = make_cost_matrix_sq_from_arrays(arrays_1, arrays_2, label_cost_sq, label_lambda)

    row_mins = np.min(cost_xy_sq, axis=1)
    col_mins = np.min(cost_xy_sq, axis=0)
    floor_sq = float(np.median(np.concatenate([row_mins, col_mins])))

    weights_1, weights_2 = arrays_1.weights, arrays_2.weights
    diag_costs_1 = arrays_1.diagonal_costs_sq(floor_sq)
    diag_costs_2 = arrays_2.diagonal_costs_sq(floor_sq)

    # Side 1: real points plus the diagonal node carrying diagram 2's mass;
    # side 2 symmetrically. Diagonal-to-diagonal transport is free.
    weights_1_ext = np.concatenate([weights_1, [float(np.sum(weights_2))]])
    weights_2_ext = np.concatenate([weights_2, [float(np.sum(weights_1))]])
    cost_ext = np.zeros((n1 + 1, n2 + 1), dtype=float)
    cost_ext[:n1, :n2] = cost_xy_sq
    cost_ext[:n1, n2] = diag_costs_1
    cost_ext[n1, :n2] = diag_costs_2

    gamma_ext, log = ot.emd(weights_1_ext, weights_2_ext, cost_ext, numItermax=num_itermax, log=True)
    hit_cap = log.get("warning") is not None
    objective_raw = float(np.sum(gamma_ext * cost_ext))
    OT_sq = objective_raw
    OT_distance = float(np.sqrt(max(OT_sq, 0.0)))

    return _with_log(OT_distance, gamma_ext, cost_xy_sq, cost_ext, weights_1_ext, weights_2_ext, hit_cap, return_log=return_log)


def topk_real_match_rows(
    i_id,
    j_id,
    persistence_diagram_1,
    persistence_diagram_2,
    gamma_ext,
    cost_xy_sq,
    cost_ext,
    k=OT_TOP_K_MATCHES,
    gamma_threshold=OT_GAMMA_THRESHOLD,
    rank=OT_RANK_BY,
):
    if gamma_ext is None or cost_xy_sq is None:
        return []

    n1, n2 = cost_xy_sq.shape
    gamma_xy = gamma_ext[:n1, :n2]
    mask = gamma_xy > float(gamma_threshold)
    if not np.any(mask):
        return []

    ii, jj = np.where(mask)
    gamma_values = gamma_xy[ii, jj].astype(float)
    cost_sq_values = cost_xy_sq[ii, jj].astype(float)
    contrib_sq_values = gamma_values * cost_sq_values

    score = gamma_values if rank == "gamma" else contrib_sq_values
    if len(score) > k:
        selected = np.argpartition(-score, k - 1)[:k]
        selected = selected[np.argsort(-score[selected])]
    else:
        selected = np.argsort(-score)

    objective_total_raw = float(np.sum(gamma_ext * cost_ext))
    objective_real_raw = float(np.sum(gamma_xy * cost_xy_sq))

    rows = []
    for row_rank, selected_index in enumerate(selected, start=1):
        a = int(ii[selected_index])
        b = int(jj[selected_index])
        gamma_value = float(gamma_values[selected_index])
        cost_sq_value = float(cost_sq_values[selected_index])
        contrib_sq_value = float(contrib_sq_values[selected_index])

        (birth_1, death_1), label_1, base_weight_1, confidence_1 = persistence_diagram_1[a]
        (birth_2, death_2), label_2, base_weight_2, confidence_2 = persistence_diagram_2[b]

        rows.append(
            {
                "i": int(i_id),
                "j": int(j_id),
                "rank": int(row_rank),
                "rank_by": rank,
                "contrib_sq": contrib_sq_value,
                "gamma": gamma_value,
                "cost_sq": cost_sq_value,
                "cost": float(np.sqrt(max(cost_sq_value, 0.0))),
                "share_real": (contrib_sq_value / objective_real_raw) if objective_real_raw > 0 else 0.0,
                "share_total": (contrib_sq_value / objective_total_raw) if objective_total_raw > 0 else 0.0,
                "p1_birth": float(birth_1),
                "p1_death": float(death_1),
                "p1_s": int(label_1[0]),
                "p1_t": int(label_1[1]),
                "p1_weight": float(base_weight_1),
                "p1_q": float(confidence_1),
                "p2_birth": float(birth_2),
                "p2_death": float(death_2),
                "p2_s": int(label_2[0]),
                "p2_t": int(label_2[1]),
                "p2_weight": float(base_weight_2),
                "p2_q": float(confidence_2),
            }
        )

    return rows


def build_confidence_enriched_diagrams(persistence_diagrams_by_csv, graph_metadata=None):
    enriched = []
    if graph_metadata is not None and len(graph_metadata) != len(persistence_diagrams_by_csv):
        raise ValueError('Graph metadata and diagrams must have the same length')
    for matrix_index, persistence_diagram in enumerate(persistence_diagrams_by_csv):
        graph_id = matrix_index if graph_metadata is None else graph_metadata[matrix_index]['graph_id']
        reachability_matrix = load_reachability_matrix(graph_id)
        enriched.append(attach_reachability_confidence(persistence_diagram, reachability_matrix))
    return enriched


def _ot_rows_worker(row_indices, arrays, label_cost_sq, top_k, gamma_threshold, rank, num_itermax,
                    label_lambda=OT_LABEL_LAMBDA, save_matches=False):
    """All pairs (i, j>i) for the given rows; returns picklable results only."""
    results = []
    n_diagrams = len(arrays)
    for i in row_indices:
        for j in range(i + 1, n_diagrams):
            pair_label_cost = (label_cost_sq_matrix(label_cost_sq.matrix(i, j))
                               if isinstance(label_cost_sq, PairwiseSimilarities) else label_cost_sq)
            OT_distance, gamma_ext, cost_xy_sq, cost_ext, _, _, hit_cap = OT_distance_with_diag_and_conf_return_plan(
                arrays[i], arrays[j], None, label_cost_sq=pair_label_cost, num_itermax=num_itermax, return_log=True,
                label_lambda=label_lambda,
            )
            rows = topk_real_match_rows(
                i, j, arrays[i], arrays[j], gamma_ext, cost_xy_sq, cost_ext,
                k=top_k, gamma_threshold=gamma_threshold, rank=rank,
            )
            matches = real_matches(i, j, arrays[i], arrays[j], gamma_ext, cost_xy_sq) if save_matches else []
            results.append((i, j, OT_distance, hit_cap, rows, matches))
    return results


def _balanced_row_batches(n_diagrams, n_batches):
    """Contiguous row ranges with roughly equal numbers of pairs (row i has n-1-i pairs)."""
    n_batches = max(1, min(int(n_batches), n_diagrams))
    total_pairs = n_diagrams * (n_diagrams - 1) / 2
    target = total_pairs / n_batches
    batches, current, load = [], [], 0.0
    for i in range(n_diagrams):
        current.append(i)
        load += n_diagrams - 1 - i
        if load >= target and len(batches) < n_batches - 1:
            batches.append(current)
            current, load = [], 0.0
    if current:
        batches.append(current)
    return batches


def compute_OT_distance_and_save_rankings(
    persistence_diagrams_by_csv,
    similarity_matrix,
    output_npy,
    output_rankings_csv,
    output_distances_csv,
    top_k=OT_TOP_K_MATCHES,
    gamma_threshold=OT_GAMMA_THRESHOLD,
    rank=OT_RANK_BY,
    bigM_factor=OT_BIGM_FACTOR,
    n_jobs=None,
    num_itermax=OT_NUM_ITERMAX,
    infinity_allow=INFINITY_ALLOW,
    label_lambda=OT_LABEL_LAMBDA,
    shared_matches_csv=None,
):
    """Pairwise OT distance matrix plus per-pair matching rankings.

    similarity_matrix may be a PairwiseSimilarities provider, or an explicitly
    shared array for Python API callers. File inputs use graph IDs, not positions.
    Rows of the upper triangle are distributed over ``n_jobs`` worker processes
    (``config.N_JOBS`` by default). Results are streamed back in row order, so
    the CSV files have the same row order as a sequential run.
    """
    if not POT_AVAILABLE:
        raise ImportError("POT library is required for OT distance calculation.")

    label_lambda = validate_label_lambda(label_lambda)
    n_diagrams = len(persistence_diagrams_by_csv)
    distance_matrix = np.zeros((n_diagrams, n_diagrams), dtype=float)
    arrays = [as_diagram_arrays(diagram, infinity_allow) for diagram in persistence_diagrams_by_csv]
    if isinstance(similarity_matrix, PairwiseSimilarities):
        if len(similarity_matrix.graph_ids) != n_diagrams:
            raise ValueError("Pair similarities and persistence diagrams must have the same graph count")
        for diagram in arrays:
            if len(diagram) and similarity_matrix.vertex_count is not None:
                endpoints = np.concatenate([diagram.sources, diagram.targets])
                if endpoints.min() < 0 or endpoints.max() >= similarity_matrix.vertex_count:
                    raise ValueError("PD endpoint labels are outside the similarity matrix vertex set")
        label_cost_sq = similarity_matrix
    else:
        # An explicitly shared matrix remains available to Python API callers.
        label_cost_sq = label_cost_sq_matrix(similarity_matrix)

    Path(output_rankings_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(output_distances_csv).parent.mkdir(parents=True, exist_ok=True)

    ranking_fieldnames = [
        "i",
        "j",
        "rank",
        "rank_by",
        "contrib_sq",
        "gamma",
        "cost_sq",
        "cost",
        "share_real",
        "share_total",
        "p1_birth",
        "p1_death",
        "p1_s",
        "p1_t",
        "p1_weight",
        "p1_q",
        "p2_birth",
        "p2_death",
        "p2_s",
        "p2_t",
        "p2_weight",
        "p2_q",
    ]
    distance_fieldnames = ["i", "j", "OT_distance"]

    with ExitStack() as stack, open(output_rankings_csv, "w", newline="", encoding="utf-8") as rankings_file, open(
        output_distances_csv, "w", newline="", encoding="utf-8"
    ) as distances_file:
        ranking_writer = csv.DictWriter(rankings_file, fieldnames=ranking_fieldnames)
        ranking_writer.writeheader()
        distance_writer = csv.DictWriter(distances_file, fieldnames=distance_fieldnames)
        distance_writer.writeheader()

        if shared_matches_csv is not None:
            target = Path(shared_matches_csv)
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(stack.enter_context(TemporaryDirectory(dir=target.parent))) / 'matches.csv'
            match_file = stack.enter_context(tmp.open('w', newline='', encoding='utf8'))
            match_writer = csv.writer(match_file)
            match_writer.writerow(MATCH_COLUMNS)

        workers = resolve_n_jobs(n_jobs, n_diagrams)
        batches = _balanced_row_batches(n_diagrams, 1 if workers == 1 else workers * 8)
        worker_args = [(rows, arrays, label_cost_sq, top_k, gamma_threshold, rank, num_itermax, label_lambda, shared_matches_csv is not None) for rows in batches]
        print(f"OT distance: {n_diagrams * (n_diagrams - 1) // 2} pairs, {workers} worker(s), {len(batches)} batch(es)")

        capped_pairs = 0
        for batch_rows, results in zip(batches, iter_parallel(_ot_rows_worker, worker_args, n_jobs=workers), strict=True):
            print(f"OT distance rows: {batch_rows[0]}-{batch_rows[-1]}")
            for i, j, OT_distance, hit_cap, rows, matches in results:
                if shared_matches_csv is not None:
                    match_writer.writerows(matches)
                distance_matrix[i, j] = OT_distance
                distance_matrix[j, i] = OT_distance
                capped_pairs += bool(hit_cap)
                distance_writer.writerow({"i": i, "j": j, "OT_distance": OT_distance})
                for row in rows:
                    ranking_writer.writerow(row)
            rankings_file.flush()
            distances_file.flush()

        if shared_matches_csv is not None:
            if capped_pairs:
                raise RuntimeError('Incomplete optimal plans: increase OT_NUM_ITERMAX before ranking')
            match_file.close()
            tmp.replace(target)

    if capped_pairs:
        print(f"WARNING: {capped_pairs} pair(s) reached OT_NUM_ITERMAX={num_itermax} before optimality; "
              f"their distances are upper bounds. Increase OT_NUM_ITERMAX in config.py.")
    np.save(output_npy, distance_matrix)
    metadata = {"infinity_allow": bool(infinity_allow),
                "coordinate_system": "effect" if infinity_allow else "length",
                "mass_normalized": False, "label_lambda": label_lambda,
                "similarity_input": (similarity_matrix.metadata() if isinstance(similarity_matrix, PairwiseSimilarities)
                                     else {"mode": "shared"})}
    with Path(output_npy).with_suffix(".json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    return distance_matrix


def save_latest_and_timestamped_distance(distance_matrix, output_directory=OT_DISTANCE_DIR,
                                         infinity_allow=INFINITY_ALLOW, label_lambda=OT_LABEL_LAMBDA,
                                         similarity_metadata=None):
    label_lambda = validate_label_lambda(label_lambda)
    os.makedirs(output_directory, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    timestamped_path = os.path.join(output_directory, f"{OT_DISTANCE_TIMESTAMP_PREFIX}_{timestamp}.npy")
    latest_path = os.path.join(output_directory, OT_DISTANCE_OUTPUT_FILENAME)

    np.save(timestamped_path, distance_matrix)
    np.save(latest_path, distance_matrix)
    metadata = {"infinity_allow": bool(infinity_allow),
                "coordinate_system": "effect" if infinity_allow else "length",
                "mass_normalized": False, "label_lambda": label_lambda,
                "similarity_input": similarity_metadata or {"mode": "shared"}}
    for path in (latest_path, timestamped_path):
        with Path(path).with_suffix(".json").open("w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2)

    print(f"Saved OT distance matrix: {latest_path}")
    return latest_path, timestamped_path


def parse_args(argv=None):
    def boolean(value):
        if value.lower() in ("true", "1", "yes"):
            return True
        if value.lower() in ("false", "0", "no"):
            return False
        raise argparse.ArgumentTypeError("Expected true or false")

    parser = argparse.ArgumentParser(description="OT with infinite bars and effect-coordinate costs by default")
    parser.add_argument("--infinity-allow", "--infinity_allow", nargs="?", const=True,
                        type=boolean, default=INFINITY_ALLOW,
                        help="true: all bars and exp(-time) costs (default); false: finite bars and length costs")
    parser.add_argument("--label-lambda", "--label_lambda", "--lambda", type=float,
                        default=OT_LABEL_LAMBDA,
                        help="finite positive multiplier of squared label costs (default: config.OT_LABEL_LAMBDA)")
    similarity = parser.add_mutually_exclusive_group()
    similarity.add_argument("--similarity-dir", default=SIMILARITY_MATRIX_DIR,
                            help="directory of pair CSVs; a single CSV is shared automatically")
    similarity.add_argument("--similarity-matrix", metavar="CSV",
                            help="use one shared similarity CSV for every graph pair")
    parser.add_argument('--shared-scores', action='store_true', help='export complete real matches for step 07')
    args = parser.parse_args(argv)
    try:
        args.label_lambda = validate_label_lambda(args.label_lambda)
    except ValueError as exc:
        parser.error(str(exc))
    return args


if __name__ == "__main__":
    args = parse_args()
    print("=== OT Distance Calculation ===")
    start_time = time.time()

    print(f"infinity_allow={args.infinity_allow}: "
          + ("all bars, effect-coordinate costs" if args.infinity_allow else "finite bars, length-coordinate costs"))
    persistence_diagrams_by_csv, graph_metadata = load_persistence_diagrams(
        return_graph_metadata=True, infinity_allow=args.infinity_allow)
    enriched_diagrams = build_confidence_enriched_diagrams(persistence_diagrams_by_csv, graph_metadata)

    target_labels = load_target_labels()
    shared_path = args.similarity_matrix
    if shared_path is None:
        legacy_path = SIMILARITY_MATRIX_PATH if Path(args.similarity_dir).resolve() == Path(SIMILARITY_MATRIX_DIR).resolve() else None
        shared_path = find_shared_similarity(args.similarity_dir, legacy_path)
    if shared_path is not None:
        similarity_matrix = load_similarity_matrix(shared_path, target_labels)
        similarity_metadata = {"mode": "shared", "path": str(Path(shared_path).resolve())}
        if args.similarity_matrix is None:
            similarity_metadata['automatic'] = True
        print(f"Shared similarity matrix for every graph pair: {shared_path}")
    else:
        similarity_matrix = PairwiseSimilarities(
            [g["graph_id"] for g in graph_metadata], directory=args.similarity_dir, labels=target_labels)
        similarity_metadata = similarity_matrix.metadata()

    os.makedirs(OT_DISTANCE_DIR, exist_ok=True)
    # OT matrices, rankings, and cluster memberships use positions in this list.
    with open(Path(OT_DISTANCE_DIR) / 'graph_index.json', 'w', encoding='utf-8') as file:
        json.dump(graph_metadata, file, ensure_ascii=False, indent=2)
    os.makedirs(MATCHING_RANKINGS_DIR, exist_ok=True)
    latest_distance_path = os.path.join(OT_DISTANCE_DIR, OT_DISTANCE_OUTPUT_FILENAME)
    ranking_csv_path = os.path.join(MATCHING_RANKINGS_DIR, OT_MATCHING_RANKINGS_FILENAME)
    pairwise_csv_path = os.path.join(OT_DISTANCE_DIR, OT_PAIRWISE_DISTANCES_FILENAME)

    print(f"\nComputing OT distance matrix ({len(enriched_diagrams)}x{len(enriched_diagrams)})...")
    distance_matrix = compute_OT_distance_and_save_rankings(
        enriched_diagrams,
        similarity_matrix,
        output_npy=latest_distance_path,
        output_rankings_csv=ranking_csv_path,
        output_distances_csv=pairwise_csv_path,
        infinity_allow=args.infinity_allow,
        label_lambda=args.label_lambda,
        shared_matches_csv=Path(MATCHING_RANKINGS_DIR) / 'shared_matches.csv' if args.shared_scores else None,
    )
    save_latest_and_timestamped_distance(distance_matrix, infinity_allow=args.infinity_allow,
                                         label_lambda=args.label_lambda,
                                         similarity_metadata=similarity_metadata)

    elapsed = time.time() - start_time
    print(f"\nComplete: {distance_matrix.shape[0]}x{distance_matrix.shape[1]} OT distance matrix")
    print(f"Rankings: {ranking_csv_path}")
    print(f"Pairwise distances: {pairwise_csv_path}")
    print(f"Execution time: {elapsed:.2f}s ({elapsed/60:.2f} min)")
