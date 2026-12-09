"""Time steps 03-05 on synthetic weighted graphs, optionally against a baseline checkout.

Example (compare this checkout with ``main`` checked out in ../gcmag-main):

    python benchmarks/run_benchmark.py --n-vars 14 --n-graphs 60 --baseline-root ../gcmag-baseline

The script writes random DAGs (or cyclic graphs with ``--kind cyclic``) as
adjacency CSVs, runs the simplex-tree, persistence-diagram, and OT-distance
steps with the code of each checkout, reports wall-clock times, and checks that
both checkouts produce the same diagrams and OT distance matrix.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import inspect
import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent


def load_step(root: Path, filename: str, name: str):
    """Load a numbered step script from ``root`` with ``root``'s own config."""
    for module in ("config", "gcmag_parallel", "ordered_complex"):
        sys.modules.pop(module, None)
    sys.path.insert(0, str(root))
    try:
        spec = importlib.util.spec_from_file_location(name, root / filename)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


def random_graph(rng, n_vars, kind, density):
    matrix = np.zeros((n_vars, n_vars))
    if kind == "dag":
        order = rng.permutation(n_vars)
        for a in range(n_vars):
            for b in range(a + 1, n_vars):
                if rng.random() < density:
                    matrix[order[a], order[b]] = rng.uniform(0.2, 1.2)
    else:  # weights below 1 keep -log(abs(w)) positive: no negative cycles
        for a in range(n_vars):
            for b in range(n_vars):
                if a != b and rng.random() < density:
                    matrix[a, b] = rng.uniform(0.2, 0.95)
    return matrix


def write_inputs(work: Path, args) -> tuple[Path, np.ndarray]:
    rng = np.random.default_rng(args.seed)
    graph_dir = work / "weighted_graph"
    # Start from an empty directory: the pipeline steps process every CSV they
    # find, so graphs left over from a previous run with a larger --n-graphs
    # would silently be included.
    shutil.rmtree(graph_dir, ignore_errors=True)
    graph_dir.mkdir(parents=True)
    for i in range(args.n_graphs):
        pd.DataFrame(random_graph(rng, args.n_vars, args.kind, args.density)).to_csv(
            graph_dir / f"weighted_graph_{i}.csv", header=False, index=False)
    similarity = rng.uniform(0.05, 1.0, size=(args.n_vars, args.n_vars))
    similarity = (similarity + similarity.T) / 2
    np.fill_diagonal(similarity, 1.0)
    return graph_dir, similarity


def call_with_supported(function, *args, **kwargs):
    """Call ``function`` dropping keyword arguments it does not accept (older checkouts)."""
    parameters = inspect.signature(function).parameters
    accepted = {key: value for key, value in kwargs.items() if key in parameters}
    return function(*args, **accepted)


def coefficient_field(text: str):
    return "Q" if text.upper() == "Q" else int(text)


def digest(obj) -> str:
    return hashlib.sha256(pickle.dumps(obj)).hexdigest()[:12]


def count_paths(simplex_dir: Path) -> int:
    """Total number of words (simple paths) over all simplex-tree JSON files written by step 03."""
    total = 0
    for file in simplex_dir.glob("simplex_tree_*.json"):
        with open(file, encoding="utf-8") as handle:
            tree = json.load(handle)
        total += sum(len(words) for words in tree.values())
    return total


def run_pipeline(root: Path, graph_dir: Path, similarity: np.ndarray, out: Path, args, label: str) -> dict:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    simplex_dir, pd_dir, ot_dir = out / "03_simplex_tree", out / "04_persistence_diagram", out / "05_OT_distance"
    step03 = load_step(root, "03_csv_to_simplex_tree.py", f"{label}_step03")
    step04 = load_step(root, "04_simplex_tree_to_persistence_diagram.py", f"{label}_step04")
    step05 = load_step(root, "05_persistence_diagram_to_OT_distance.py", f"{label}_step05")
    # Override the step-04 settings imported from config (older checkouts ignore the backend).
    if args.coeff_field is not None:
        step04.HOMOLOGY_COEFF_FIELD = args.coeff_field
    if args.dag_backend is not None:
        step04.DAG_PERSISTENCE_BACKEND = args.dag_backend
    results = {"root": str(root), "n_jobs": args.n_jobs,
               "coeff_field": getattr(step04, "HOMOLOGY_COEFF_FIELD", None),
               "dag_backend": getattr(step04, "DAG_PERSISTENCE_BACKEND", "gudhi")}
    quiet = contextlib.redirect_stdout(io.StringIO()) if not args.verbose else contextlib.nullcontext()

    with quiet:
        t0 = time.perf_counter()
        call_with_supported(
            step03.csv_to_simplex_tree, str(graph_dir), "weighted_graph", str(simplex_dir),
            adjacency_matrix_processing_function=step03.get_weight_transform(args.weight_transform),
            n_jobs=args.n_jobs,
        )
        results["step03_s"] = time.perf_counter() - t0
        results["json_mb"] = sum(f.stat().st_size for f in simplex_dir.glob("*.json")) / 1e6
        # Size of the ordered complexes: one word per simple path between a reachable vertex pair.
        results["paths_total"] = count_paths(simplex_dir)
        results["paths_per_graph_mean"] = results["paths_total"] / args.n_graphs

        t0 = time.perf_counter()
        trees, augmentations, diagrams, degrees = call_with_supported(
            step04.run_persistent_homology_analysis, str(simplex_dir), return_degrees=True, n_jobs=args.n_jobs,
        )
        step04.save_persistent_homology_results(
            trees, augmentations, diagrams, output_dir=str(pd_dir),
            graph_metadata=step04.load_graph_manifest(str(simplex_dir)), ibmh_degrees=degrees,
        )
        results["step04_s"] = time.perf_counter() - t0
        if len(diagrams) != args.n_graphs:
            raise RuntimeError(f"{label}: expected {args.n_graphs} diagrams but step 04 produced {len(diagrams)}; "
                               f"check for stale files in {graph_dir}")
        sizes = [len(d) for d in diagrams]
        results["diagram_points_mean"] = float(np.mean(sizes))
        results["diagram_points_max"] = int(max(sizes))
        results["diagrams_digest"] = digest([[(round(b, 9), round(d, 9), tuple(p)) for (b, d), p, _ in diag]
                                             for diag in diagrams])

        if "05" in args.steps:
            enriched = step05.build_confidence_enriched_diagrams(diagrams)
            ot_dir.mkdir()
            t0 = time.perf_counter()
            distance = call_with_supported(
                step05.compute_OT_distance_and_save_rankings, enriched, similarity,
                str(ot_dir / "latest_OT_distance.npy"), str(ot_dir / "rankings.csv"), str(ot_dir / "pairwise.csv"),
                n_jobs=args.n_jobs,
            )
            results["step05_s"] = time.perf_counter() - t0
            results["ot_pairs"] = int(len(diagrams) * (len(diagrams) - 1) // 2)
            results["distance_matrix"] = distance
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-vars", type=int, default=14, help="vertices per graph")
    parser.add_argument("--n-graphs", type=int, default=60)
    parser.add_argument("--kind", choices=["dag", "cyclic"], default="dag")
    parser.add_argument("--density", type=float, default=0.6, help="edge probability")
    parser.add_argument("--weight-transform", default="neglogabs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=None, help="worker processes (default: config.N_JOBS)")
    parser.add_argument("--steps", nargs="+", default=["03", "04", "05"], choices=["03", "04", "05"])
    parser.add_argument("--coeff-field", type=coefficient_field, default=None,
                        help='iBMH coefficient field for step 04: a prime or "Q" (default: config.HOMOLOGY_COEFF_FIELD)')
    parser.add_argument("--dag-backend", choices=["boundary", "gudhi"], default=None,
                        help="step-04 backend for DAGs (default: config.DAG_PERSISTENCE_BACKEND)")
    parser.add_argument("--baseline-root", type=Path, default=None,
                        help="another checkout (e.g. main) to time on the same inputs")
    parser.add_argument("--work-dir", type=Path, default=HERE / "work")
    parser.add_argument("--json", type=Path, default=None, help="write the results to this JSON file")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    work = args.work_dir.resolve()
    graph_dir, similarity = write_inputs(work, args)
    print(f"{args.n_graphs} {args.kind} graphs, {args.n_vars} vertices, density {args.density}, "
          f"cpu_count={os.cpu_count()}, n_jobs={args.n_jobs if args.n_jobs is not None else 'config.N_JOBS'}, "
          f"coeff_field={args.coeff_field if args.coeff_field is not None else 'config'}, "
          f"dag_backend={args.dag_backend or 'config'}")

    runs = {}
    if args.baseline_root is not None:
        print("Running baseline ...", flush=True)
        runs["baseline"] = run_pipeline(args.baseline_root.resolve(), graph_dir, similarity, work / "baseline", args, "baseline")
    print("Running current ...", flush=True)
    runs["current"] = run_pipeline(DEFAULT_ROOT, graph_dir, similarity, work / "current", args, "current")

    current = runs["current"]
    print(f"\npaths per graph: mean {current['paths_per_graph_mean']:.0f}; "
          f"diagram points: mean {current['diagram_points_mean']:.1f}, max {current['diagram_points_max']}; "
          f"step 03 output {current['json_mb']:.2f} MB")
    header = f"{'step':<8}" + "".join(f"{name:>14}" for name in runs) + ("{:>10}".format("speedup") if len(runs) > 1 else "")
    print(header)
    for key, name in (("step03_s", "03"), ("step04_s", "04"), ("step05_s", "05")):
        if key not in current:
            continue
        line = f"{name:<8}" + "".join(f"{runs[r][key]:>13.2f}s" for r in runs)
        if "baseline" in runs:
            line += f"{runs['baseline'][key] / current[key]:>9.1f}x"
        print(line)
    total = {r: sum(v for k, v in runs[r].items() if k.endswith("_s")) for r in runs}
    line = f"{'total':<8}" + "".join(f"{total[r]:>13.2f}s" for r in runs)
    if "baseline" in runs:
        line += f"{total['baseline'] / total['current']:>9.1f}x"
    print(line)

    if "baseline" in runs:
        same_diagrams = runs["baseline"]["diagrams_digest"] == current["diagrams_digest"]
        print(f"\nidentical persistence diagrams: {same_diagrams}")
        if "distance_matrix" in current:
            delta = float(np.max(np.abs(runs["baseline"]["distance_matrix"] - current["distance_matrix"])))
            print(f"max |OT distance difference|: {delta:.2e}")
            current["max_ot_distance_difference"] = delta
        current["identical_diagrams"] = same_diagrams

    if args.json:
        serializable = {r: {k: v for k, v in run.items() if k != "distance_matrix"} for r, run in runs.items()}
        serializable["config"] = vars(args) | {"work_dir": str(work), "baseline_root": str(args.baseline_root)}
        args.json.write_text(json.dumps(serializable, indent=2, default=str), encoding="utf-8")
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
