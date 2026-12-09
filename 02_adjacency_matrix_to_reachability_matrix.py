import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    ADJACENCY_MATRIX_DIR,
    LINGAM_BACKEND,
    REACHABILITY_BOOTSTRAP_RANDOM_STATE,
    REACHABILITY_BOOTSTRAP_SAMPLES,
    REACHABILITY_MATRIX_DIR,
    REACHABILITY_METHOD,
    REACHABILITY_MIN_EFFECT,
    REACHABILITY_OUTPUT_OFFSET,
    REACHABILITY_ROUND_DIGITS,
    STD_DATASET_DIR,
    STD_DATASET_PATTERN,
)
from gcmag_causal import (
    estimate_adjacency_matrix,
    extract_index,
    find_std_dataset_files,
    load_numeric_dataset,
)
from gcmag_parallel import run_parallel


def find_adjacency_matrix_files(input_dir: Path) -> list[Path]:
    return sorted(
        input_dir.glob("adjacency_matrix_*.csv"),
        key=lambda p: (extract_index(p, 10**12), p.name),
    )


def load_adjacency_matrix(path: Path) -> np.ndarray:
    return pd.read_csv(path, header=None).to_numpy(dtype=float)


def reachability_matrix_from_lingam_adjacency(adjacency_matrix: np.ndarray, min_effect: float) -> np.ndarray:
    adjacency_matrix = np.asarray(adjacency_matrix, dtype=float)
    if (adjacency_matrix.ndim != 2 or adjacency_matrix.shape[0] == 0
            or adjacency_matrix.shape[0] != adjacency_matrix.shape[1]
            or not np.all(np.isfinite(adjacency_matrix))):
        raise ValueError("Expected a finite, nonempty square LiNGAM adjacency matrix")
    if not np.isfinite(min_effect) or min_effect <= 0:
        raise ValueError("min_effect must be positive and finite")
    # LiNGAM B[target, source]; saved R[source, target] matches iBMH labels.
    direct_edges = np.abs(adjacency_matrix).T >= float(min_effect)
    np.fill_diagonal(direct_edges, False)

    n_vertices = direct_edges.shape[0]
    reachable = np.zeros((n_vertices, n_vertices), dtype=bool)

    for source in range(n_vertices):
        visited = np.zeros(n_vertices, dtype=bool)
        visited[source] = True
        queue = [source]
        head = 0

        while head < len(queue):
            current = queue[head]
            head += 1
            for target in np.flatnonzero(direct_edges[current]):
                if not visited[target]:
                    visited[target] = True
                    queue.append(target)

        reachable[source, :] = visited

    return reachable.astype(float)


def bootstrap_reachability_matrix(
    dataset,
    n_bootstraps: int = REACHABILITY_BOOTSTRAP_SAMPLES,
    min_effect: float = REACHABILITY_MIN_EFFECT,
    random_state: int = REACHABILITY_BOOTSTRAP_RANDOM_STATE,
) -> np.ndarray:
    """Average thresholded reachability AFTER fitting each iid row resample.

    Each replicate draws n complete rows with replacement from the n-row
    dataset, preserving the contemporaneous relationships between columns.
    This is the manuscript's ordinary bootstrap, not a time-series bootstrap.
    A failed fit aborts the calculation rather than changing its denominator.
    """
    values = np.asarray(dataset, dtype=np.float64)
    if (values.ndim != 2 or values.shape[0] < 2 or values.shape[1] == 0
            or not np.all(np.isfinite(values))):
        raise ValueError("Bootstrap requires finite data with at least two rows and one column")
    if not isinstance(n_bootstraps, (int, np.integer)) or n_bootstraps < 1:
        raise ValueError("n_bootstraps must be a positive integer")
    if not np.isfinite(min_effect) or min_effect <= 0:
        raise ValueError("min_effect must be positive and finite")

    rng = np.random.default_rng(random_state)
    counts = np.zeros((values.shape[1], values.shape[1]), dtype=np.int64)
    for replicate in range(n_bootstraps):
        rows = rng.integers(0, len(values), size=len(values))
        model_seed = int(rng.integers(0, np.iinfo(np.int32).max))
        try:
            adjacency = estimate_adjacency_matrix(values[rows], random_state=model_seed)
            if adjacency.shape != counts.shape:
                raise ValueError("Bootstrap adjacency shape does not match the dataset columns")
            counts += reachability_matrix_from_lingam_adjacency(adjacency, min_effect).astype(np.int64)
        except Exception as exc:
            raise RuntimeError(
                f"DirectLiNGAM bootstrap replicate {replicate + 1}/{n_bootstraps} failed"
            ) from exc
    return counts / n_bootstraps


def dataset_random_state(random_state: int, dataset_index: int) -> int:
    """Give each dataset a stable seed independent of worker/order/subset."""
    return int(np.random.SeedSequence([random_state, dataset_index]).generate_state(1)[0])


def process_adjacency_matrix(
    input_path: Path,
    output_dir: Path,
    input_index: int,
    min_effect: float,
    round_digits: int | None,
    output_offset: int,
    dataset_path: Path | None = None,
    method: str = REACHABILITY_METHOD,
    n_bootstraps: int = REACHABILITY_BOOTSTRAP_SAMPLES,
    random_state: int = REACHABILITY_BOOTSTRAP_RANDOM_STATE,
) -> Path:
    adjacency_matrix = load_adjacency_matrix(input_path)
    # Validate the original graph, but never count it as a bootstrap replicate.
    original_reachability = reachability_matrix_from_lingam_adjacency(adjacency_matrix, min_effect)
    metadata = {
        "method": method,
        "adjacency_file": input_path.name,
        "graph_id": input_index,
        "min_effect": min_effect,
        "orientation": "row=source, column=target",
        "diagonal": "reflexive reachability (1)",
        "round_digits": round_digits,
    }
    if method == "bootstrap":
        if dataset_path is None:
            raise ValueError("Bootstrap reliability requires the corresponding standardized dataset")
        dataset = load_numeric_dataset(dataset_path)
        if len(dataset.columns) != adjacency_matrix.shape[0]:
            raise ValueError(f"Dataset/adjacency column count mismatch: {dataset_path}")
        seed = dataset_random_state(random_state, input_index)
        reachability_matrix = bootstrap_reachability_matrix(dataset, n_bootstraps, min_effect, seed)
        metadata.update({
            "dataset_file": dataset_path.name,
            "columns": list(dataset.columns),
            "sample_size": len(dataset),
            "n_bootstraps": n_bootstraps,
            "random_state": random_state,
            "dataset_random_state": seed,
            "resampling": "iid complete rows, with replacement, original sample size",
            "lingam_backend": LINGAM_BACKEND,
        })
    elif method == "deterministic":
        reachability_matrix = original_reachability
        metadata["n_bootstraps"] = 0
    else:
        raise ValueError(f"Unknown reachability method: {method}")

    if round_digits is not None:
        if round_digits < 0:
            raise ValueError("round_digits must be nonnegative or None")
        reachability_matrix = np.round(reachability_matrix, int(round_digits))

    output_dir.mkdir(parents=True, exist_ok=True)
    output_index = input_index + int(output_offset)
    output_path = output_dir / f"reachprob_{output_index}.csv"
    pd.DataFrame(reachability_matrix).to_csv(output_path, index=False, header=False, float_format="%.17g")
    output_path.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Estimate bootstrap reachability reliability for DirectLiNGAM graphs.")
    parser.add_argument("--input-dir", default=ADJACENCY_MATRIX_DIR)
    parser.add_argument("--output-dir", default=REACHABILITY_MATRIX_DIR)
    parser.add_argument("--dataset-dir", default=STD_DATASET_DIR,
                        help="Standardized datasets used by step 01; required in bootstrap mode")
    parser.add_argument("--dataset-pattern", default=STD_DATASET_PATTERN)
    parser.add_argument("--method", choices=("bootstrap", "deterministic"), default=REACHABILITY_METHOD)
    parser.add_argument("--n-bootstraps", type=int, default=REACHABILITY_BOOTSTRAP_SAMPLES)
    parser.add_argument("--random-state", type=int, default=REACHABILITY_BOOTSTRAP_RANDOM_STATE)
    parser.add_argument("--n-jobs", type=int, default=None,
                        help="Parallelize independent datasets; inherits GCMAG_N_JOBS by default")
    parser.add_argument("--min-effect", type=float, default=REACHABILITY_MIN_EFFECT)
    parser.add_argument("--round-digits", type=int, default=REACHABILITY_ROUND_DIGITS)
    parser.add_argument("--output-offset", type=int, default=REACHABILITY_OUTPUT_OFFSET)
    args = parser.parse_args()
    if args.n_bootstraps < 1:
        parser.error("--n-bootstraps must be positive")
    if args.random_state < 0:
        parser.error("--random-state must be nonnegative")
    if not np.isfinite(args.min_effect) or args.min_effect <= 0:
        parser.error("--min-effect must be positive and finite")
    if args.round_digits is not None and args.round_digits < 0:
        parser.error("--round-digits must be nonnegative")
    if args.n_jobs == 0:
        parser.error("--n-jobs must be nonzero")

    start_time = time.time()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    print("=== Causal Reachability Reliability ===")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Minimum effect: {args.min_effect}")
    print(f"Method: {args.method}")
    if args.method == "bootstrap":
        print(f"DirectLiNGAM backend: {LINGAM_BACKEND}")
        print(f"Bootstrap samples per dataset: {args.n_bootstraps}; random state: {args.random_state}")
    else:
        print("Deterministic mode: 0/1 reachability, NOT bootstrap reliability")

    if not input_dir.exists():
        raise FileNotFoundError(f"Adjacency matrix directory not found: {input_dir}")

    adjacency_matrix_files = find_adjacency_matrix_files(input_dir)
    if not adjacency_matrix_files:
        raise FileNotFoundError(f"No adjacency_matrix_*.csv files found in: {input_dir}")

    datasets_by_index = {}
    if args.method == "bootstrap":
        dataset_dir = Path(args.dataset_dir)
        if not dataset_dir.is_dir():
            raise FileNotFoundError(f"Bootstrap standardized dataset directory not found: {dataset_dir}")
        for fallback_index, path in enumerate(find_std_dataset_files(dataset_dir, args.dataset_pattern)):
            index = extract_index(path, fallback_index)
            if index in datasets_by_index:
                raise ValueError(f"Duplicate standardized dataset ID {index}")
            datasets_by_index[index] = path

    jobs = []
    seen_indices = set()
    for fallback_index, input_path in enumerate(adjacency_matrix_files):
        input_index = extract_index(input_path, fallback_index)
        if input_index in seen_indices:
            raise ValueError(f"Duplicate adjacency matrix ID {input_index}")
        seen_indices.add(input_index)
        dataset_path = datasets_by_index.get(input_index)
        if args.method == "bootstrap" and dataset_path is None:
            raise FileNotFoundError(f"No standardized dataset for graph ID {input_index}; bootstrap cannot use adjacency alone")
        jobs.append((
            input_path,
            output_dir,
            input_index,
            args.min_effect,
            args.round_digits,
            args.output_offset,
            dataset_path,
            args.method,
            args.n_bootstraps,
            args.random_state,
        ))
    output_paths = run_parallel(process_adjacency_matrix, jobs, n_jobs=args.n_jobs)
    for job, output_path in zip(jobs, output_paths, strict=True):
        input_path = job[0]
        print(f"✓ {input_path.name} -> {output_path.name}")

    elapsed = time.time() - start_time
    print(f"\n✅ Complete: {len(adjacency_matrix_files)} reachability matrices")
    print(f"📁 Saved to: {output_dir}/")
    print(f"⏱️ Execution time: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
