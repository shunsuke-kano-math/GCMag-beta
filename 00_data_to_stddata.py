import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    DATASET_DIR,
    DATASET_PATTERN,
    STD_DATASET_DIR,
    STANDARDIZATION_METHOD,
)


def extract_index(path: Path, fallback: int) -> int:
    match = re.search(r"_(\d+)\.csv$", path.name)
    return int(match.group(1)) if match else fallback


def find_dataset_files(input_dir: Path, pattern_text: str) -> list[Path]:
    files = sorted(
        input_dir.glob(f"*{pattern_text}*.csv"),
        key=lambda p: (extract_index(p, 10**12), p.name),
    )
    if files:
        return files
    return sorted(input_dir.glob("*.csv"), key=lambda p: (extract_index(p, 10**12), p.name))


def standardize_dataframe(dataframe: pd.DataFrame, method: str) -> pd.DataFrame:
    method = method.lower()
    if method in {"", "none", "pass_through", "identity"}:
        return dataframe.copy()

    if method == "zscore":
        standardized = dataframe.copy()
        numeric_columns = standardized.select_dtypes(include=[np.number]).columns
        values = standardized[numeric_columns]
        std = values.std(ddof=0).replace(0, 1.0)
        standardized[numeric_columns] = (values - values.mean()) / std
        return standardized

    raise ValueError(f"Unsupported standardization method: {method}")


def process_dataset_file(input_path: Path, output_dir: Path, method: str, output_index: int) -> Path:
    dataframe = pd.read_csv(input_path)
    standardized = standardize_dataframe(dataframe, method)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"std_dataset_{output_index}.csv"
    standardized.to_csv(output_path, index=False)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Standardize first_input dataset CSV files.")
    parser.add_argument("--input-dir", default=DATASET_DIR)
    parser.add_argument("--output-dir", default=STD_DATASET_DIR)
    parser.add_argument("--pattern", default=DATASET_PATTERN)
    parser.add_argument("--method", default=STANDARDIZATION_METHOD)
    args = parser.parse_args()

    start_time = time.time()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    print("=== Data Standardization ===")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Method: {args.method}")

    if not input_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {input_dir}")

    dataset_files = find_dataset_files(input_dir, args.pattern)
    if not dataset_files:
        raise FileNotFoundError(f"No dataset CSV files found in: {input_dir}")

    for fallback_index, input_path in enumerate(dataset_files):
        output_index = extract_index(input_path, fallback_index)
        output_path = process_dataset_file(input_path, output_dir, args.method, output_index)
        print(f"✓ {input_path.name} -> {output_path.name}")

    elapsed = time.time() - start_time
    print(f"\n✅ Complete: {len(dataset_files)} standardized datasets")
    print(f"📁 Saved to: {output_dir}/")
    print(f"⏱️ Execution time: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
