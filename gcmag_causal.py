"""Shared data loading and DirectLiNGAM fitting for the causal wrapper."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from config import LINGAM_BACKEND, LINGAM_RANDOM_STATE


def extract_index(path: Path, fallback: int) -> int:
    match = re.search(r"_(\d+)\.csv$", path.name)
    return int(match.group(1)) if match else fallback


def find_std_dataset_files(input_dir: Path, pattern_text: str) -> list[Path]:
    files = sorted(
        input_dir.glob(f"*{pattern_text}*.csv"),
        key=lambda p: (extract_index(p, 10**12), p.name),
    )
    if files:
        return files
    return sorted(input_dir.glob("*.csv"), key=lambda p: (extract_index(p, 10**12), p.name))


def load_numeric_dataset(path: Path) -> pd.DataFrame:
    dataframe = pd.read_csv(path)
    numeric = dataframe.select_dtypes(include=[np.number]).copy()
    if numeric.empty:
        raise ValueError(f"No numeric columns found in: {path}")

    before = len(numeric)
    numeric = numeric.dropna(axis=0, how="any")
    if numeric.empty:
        raise ValueError(f"All rows contain missing values after numeric filtering: {path}")
    if len(numeric) != before:
        print(f"  dropped rows with missing values: {before - len(numeric)}")
    return numeric


def build_direct_lingam_model(random_state=LINGAM_RANDOM_STATE, backend=None):
    backend = LINGAM_BACKEND if backend is None else backend
    if backend not in ("fast", "reference"):
        raise ValueError(f"Unknown DirectLiNGAM backend: {backend!r}; use 'fast' or 'reference'")
    # Keep graph-only/deterministic reachability usable without this dependency.
    try:
        import lingam
    except ImportError as exc:
        raise ImportError("lingam is required. Install with: pip install lingam") from exc
    if backend == "fast":
        from gcmag_fast_lingam import FastDirectLiNGAM
        return FastDirectLiNGAM(random_state=random_state)
    return lingam.DirectLiNGAM(random_state=random_state)


def estimate_adjacency_matrix(dataset, random_state=LINGAM_RANDOM_STATE, backend=None) -> np.ndarray:
    model = build_direct_lingam_model(random_state=random_state, backend=backend)
    model.fit(np.asarray(dataset, dtype=np.float64))
    return np.asarray(model.adjacency_matrix_, dtype=float)
