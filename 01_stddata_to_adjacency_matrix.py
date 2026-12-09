import argparse
import time
from pathlib import Path

import pandas as pd

from config import (
    ADJACENCY_MATRIX_DIR,
    LINGAM_BACKEND,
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


def process_std_dataset(input_path: Path, output_dir: Path, output_index: int) -> Path:
    dataset = load_numeric_dataset(input_path)
    adjacency_matrix = estimate_adjacency_matrix(dataset)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"adjacency_matrix_{output_index}.csv"
    pd.DataFrame(adjacency_matrix).to_csv(output_path, index=False, header=False)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Estimate DirectLiNGAM adjacency matrices.")
    parser.add_argument("--input-dir", default=STD_DATASET_DIR)
    parser.add_argument("--output-dir", default=ADJACENCY_MATRIX_DIR)
    parser.add_argument("--pattern", default=STD_DATASET_PATTERN)
    args = parser.parse_args()

    start_time = time.time()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    print("=== Standardized Data to Adjacency Matrix ===")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"DirectLiNGAM backend: {LINGAM_BACKEND}")

    if not input_dir.exists():
        raise FileNotFoundError(f"Standardized dataset directory not found: {input_dir}")

    std_dataset_files = find_std_dataset_files(input_dir, args.pattern)
    if not std_dataset_files:
        raise FileNotFoundError(f"No standardized dataset CSV files found in: {input_dir}")

    # Datasets are independent: fit one DirectLiNGAM model per worker process.
    jobs = [
        (input_path, output_dir, extract_index(input_path, fallback_index))
        for fallback_index, input_path in enumerate(std_dataset_files)
    ]
    output_paths = run_parallel(process_std_dataset, jobs)
    for (input_path, _, _), output_path in zip(jobs, output_paths, strict=True):
        print(f"✓ {input_path.name} -> {output_path.name}")

    elapsed = time.time() - start_time
    print(f"\n✅ Complete: {len(std_dataset_files)} adjacency matrices")
    print(f"📁 Saved to: {output_dir}/")
    print(f"⏱️ Execution time: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
