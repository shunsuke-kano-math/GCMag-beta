"""Graph-pair similarity inputs and pooled correlations for the causal wrapper."""

import json
import pickle
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from gcmag_causal import load_numeric_dataset
from config import SIMILARITY_MATRIX_PATH


def validate_similarity(matrix, source="similarity matrix"):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
        raise ValueError(f"Expected a nonempty square similarity matrix: {source}")
    if not np.isfinite(matrix).all() or (np.abs(matrix) > 1 + 1e-12).any():
        raise ValueError(f"Similarity entries must be finite and in [-1, 1]: {source}")
    return np.clip(matrix, -1, 1)


def load_similarity_matrix(csv_file_path=SIMILARITY_MATRIX_PATH, target_labels=None):
    """Load a headerless matrix or align both axes of a labeled CSV."""
    path = Path(csv_file_path)
    raw = pd.read_csv(path, header=None)
    try:
        values = raw.to_numpy(dtype=float)
    except (TypeError, ValueError):
        values = None
    labeled_size = target_labels is not None and raw.shape == (len(target_labels) + 1, len(target_labels) + 1)
    blank_corner = pd.isna(raw.iat[0, 0])
    if values is not None and raw.shape[0] == raw.shape[1] and not labeled_size and not blank_corner:
        if target_labels is not None and len(target_labels) != len(values):
            raise ValueError(f"Matrix size does not match label.txt: {path}")
        return validate_similarity(values, path)
    frame = pd.read_csv(path, index_col=0)
    frame.index = frame.index.map(str)
    frame.columns = frame.columns.map(str)
    if not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError(f"Duplicate similarity labels: {path}")
    if target_labels is not None:
        labels = list(map(str, target_labels))
        if len(set(labels)) != len(labels):
            raise ValueError("Duplicate target labels")
        if set(labels) != set(frame.index) or set(labels) != set(frame.columns):
            raise ValueError(f"Similarity labels do not match label.txt: {path}")
        frame = frame.loc[labels, labels]
    elif list(frame.index) != list(frame.columns):
        raise ValueError(f"Provide label.txt to align differently ordered similarity axes: {path}")
    return validate_similarity(frame.to_numpy(dtype=float), path)


def find_shared_similarity(directory, legacy_path=None):
    """Recognize a lone user CSV or the pre-pairwise shared-file location.

    A generated directory's manifest explicitly declares pair identities, even
    when there is only one pair. Never reinterpret that cache as a shared input.
    Multiple user CSVs retain the existing pair-specific rules. A legacy file
    does not override CSV inputs in the selected directory.
    """
    directory = Path(directory)
    if (directory / 'manifest.json').exists():
        return None
    files = sorted(directory.glob('*.csv'))
    if len(files) == 1:
        return files[0]
    if not files and legacy_path is not None and Path(legacy_path).is_file():
        return Path(legacy_path)
    return None


def pair_file(directory, first, second):
    """Find one orientation; the boolean says its matrix needs transposing."""
    directory = Path(directory)
    forward = directory / f"similarity_{first}_{second}.csv"
    reverse = directory / f"similarity_{second}_{first}.csv"
    if forward.exists() and reverse.exists():
        raise ValueError(f"Provide only one orientation for pair ({first}, {second})")
    if forward.exists():
        return forward, False
    if reverse.exists():
        return reverse, True
    return None


class PairwiseSimilarities:
    """Picklable provider keyed by graph IDs, queried by PD-list positions.

    File-backed inputs are validated before OT starts, then read one pair at a
    time in workers. In-memory mappings use graph-ID tuples as their keys.
    """

    def __init__(self, graph_ids, *, directory=None, matrices=None, labels=None):
        self.graph_ids = list(graph_ids)
        if len(set(self.graph_ids)) != len(self.graph_ids):
            raise ValueError("Graph IDs must be unique")
        if (directory is None) == (matrices is None):
            raise ValueError("Provide either a similarity directory or a matrix mapping")
        self.directory = str(Path(directory).resolve()) if directory is not None else None
        self.labels = labels
        self.items = {}
        self.vertex_count = None
        if directory is not None and (Path(directory) / 'manifest.json').exists():
            manifest = json.loads((Path(directory) / 'manifest.json').read_text(encoding='utf-8'))
            if manifest.get('status') != 'complete' or set(manifest.get('graph_ids', [])) != set(self.graph_ids):
                raise ValueError('Incomplete or stale pair similarities; rerun causal wrapper step 05')
        for first, second in combinations(sorted(self.graph_ids), 2):
            if directory is not None:
                entry = pair_file(directory, first, second)
                if entry is None:
                    raise FileNotFoundError(f"Missing similarity_{first}_{second}.csv in {directory}")
                path, reverse = entry
                matrix = load_similarity_matrix(path, labels)
                self.items[first, second] = (str(path.resolve()), reverse)
            else:
                forward, reverse = (first, second), (second, first)
                if forward in matrices and reverse in matrices:
                    raise ValueError(f"Provide only one orientation for pair {forward}")
                if forward in matrices:
                    matrix = matrices[forward]
                elif reverse in matrices:
                    matrix = np.asarray(matrices[reverse]).T
                else:
                    raise ValueError(f"Missing similarity matrix for graph IDs {forward}")
                matrix = validate_similarity(matrix, str(forward))
                self.items[forward] = matrix
            if self.vertex_count is not None and len(matrix) != self.vertex_count:
                raise ValueError('All pair similarities must use the same vertex set')
            self.vertex_count = len(matrix)

    def matrix(self, i, j):
        first, second = self.graph_ids[i], self.graph_ids[j]
        entry = self.items[min(first, second), max(first, second)]
        if self.directory is None:
            matrix = entry
        else:
            path, reverse = entry
            matrix = load_similarity_matrix(path, self.labels)
            if reverse:
                matrix = matrix.T
        return matrix if first < second else matrix.T

    def metadata(self):
        return {"mode": "pairwise", "graph_ids": self.graph_ids, "directory": self.directory}


def pooled_correlation(first, second):
    """Pearson correlation after vertical concatenation, with no row pairing."""
    if list(first.columns) != list(second.columns):
        raise ValueError("Numeric dataset columns must have the same names and order as graph vertices")
    pooled = pd.concat([first, second], ignore_index=True)
    values = pooled.to_numpy(dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Pooled correlation requires at least two finite observations")
    constant = pooled.columns[pooled.nunique() < 2].tolist()
    if constant:
        raise ValueError(f"Undefined pooled correlation for constant columns {constant}; supply a manual pair matrix")
    return validate_similarity(pooled.corr(method="pearson").to_numpy(), "pooled correlation")


def prepare_causal_similarities(graph_metadata, dataset_dir, manual_dir, output_dir, labels=None):
    """Resolve manual overrides and freshly generate the other active pairs.

    Datasets are exactly the std_dataset_<graph_id>.csv files used for graph
    inference. Generated files are never reused as manual overrides.
    """
    ids = [g['graph_id'] for g in graph_metadata]
    if len(set(ids)) != len(ids):
        raise ValueError("Graph IDs must be unique")
    output_dir, manual_dir = Path(output_dir), Path(manual_dir)
    if output_dir.resolve() == manual_dir.resolve():
        raise ValueError("Generated and manual similarity directories must differ")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / 'manifest.json'
    manifest = {"status": "in_progress", "graph_ids": ids, "pairs": []}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    datasets = {}
    for first, second in combinations(sorted(ids), 2):
        supplied = pair_file(manual_dir, first, second)
        if supplied:
            path, reverse = supplied
            matrix = load_similarity_matrix(path, labels)
            if reverse:
                matrix = matrix.T
            source = {"kind": "manual", "path": str(path.resolve())}
        else:
            paths = [Path(dataset_dir) / f'std_dataset_{gid}.csv' for gid in (first, second)]
            for gid, path in zip((first, second), paths):
                if gid not in datasets:
                    frame = load_numeric_dataset(path)
                    if labels is not None and list(frame.columns) != list(labels):
                        raise ValueError(f"label.txt order must match numeric dataset columns: {path}")
                    datasets[gid] = frame
            try:
                matrix = pooled_correlation(datasets[first], datasets[second])
            except ValueError as exc:
                raise ValueError(f"Graph pair ({first}, {second}): {exc}") from exc
            source = {"kind": "pooled_pearson", "datasets": [str(p.resolve()) for p in paths],
                      "columns": list(datasets[first].columns),
                      "sample_counts": [len(datasets[g]) for g in (first, second)]}
        filename = f'similarity_{first}_{second}.csv'
        pd.DataFrame(matrix).to_csv(output_dir / filename, header=False, index=False)
        manifest['pairs'].append({"graph_ids": [first, second], "file": filename, **source})
    manifest['status'] = 'complete'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return output_dir


def prepare_causal_similarities_from_cache(cache_path, dataset_dir, manual_dir, output_dir, label_path):
    with Path(cache_path).open('rb') as file:
        data = pickle.load(file)
    graphs = data.get('graphs')
    if graphs is None or len(graphs) != len(data['pdss']):
        raise ValueError('Missing graph identity metadata; rerun steps 03 and 04')
    labels = None
    if Path(label_path).exists():
        labels = [line.strip() for line in Path(label_path).read_text(encoding='utf-8').splitlines() if line.strip()]
    return prepare_causal_similarities(graphs, dataset_dir, manual_dir, output_dir, labels)
