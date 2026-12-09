"""Shared adapter from edge lists to the repository's iBMH pipeline."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

EXAMPLE_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXAMPLE_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(errors="replace")


def _load_step(filename: str, module_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, REPO_ROOT / filename)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load pipeline step: {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def edge_frame_to_adjacency(edges: pd.DataFrame, n_vars: int = 10) -> np.ndarray:
    matrix = np.zeros((n_vars, n_vars), dtype=float)
    for edge in edges.itertuples(index=False):
        matrix[int(edge.source), int(edge.target)] = abs(float(edge.weight))
    return matrix


def print_hyperparameters(title: str, hyperparameters: dict) -> None:
    """Print a named collection of hyperparameters in insertion order."""
    print(f"=== {title} ===")
    for name, value in hyperparameters.items():
        print(f"{name}: {value}")


def save_hyperparameters(hyperparameters: dict, output_path: Path) -> None:
    """Save hyperparameters as a readable JSON document."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(hyperparameters, indent=2) + "\n",
        encoding="utf-8",
    )


def _diagram_features(gudhi_trees: list, diagrams: list, n_vars: int) -> np.ndarray:
    """Vectorize the pair-indexed iBMH family without losing empty diagrams."""
    rows = []
    for graph_index, graph_trees in enumerate(gudhi_trees):
        by_pair = {tuple(pair): [] for _tree, pair in graph_trees}
        for interval, pair, weight in diagrams[graph_index]:
            by_pair.setdefault(tuple(pair), []).append((interval, weight))
        features = []
        for source in range(n_vars):
            for target in range(n_vars):
                if source == target:
                    continue
                pair_diagram = by_pair.get((source, target))
                if pair_diagram is None:
                    features.extend((0.0, 0.0, 0.0, 0.0))
                    continue
                lifetimes = [float(interval[1] - interval[0]) for interval, _ in pair_diagram]
                features.extend((1.0, float(len(pair_diagram)),
                                 float(sum(lifetimes)),
                                 float(sum(weight for _, weight in pair_diagram))))
        rows.append(features)
    return np.asarray(rows, dtype=float)


def cluster_weighted_graphs(
    graphs: list[np.ndarray],
    work_dir: Path,
    n_clusters: int = 5,
    linkage: str = "ward",
    weight_transform: str = "neglogabs",
    feature_presence_weight: float = 10.0,
    feature_scaler: str = "standard",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute pair-indexed repository iBMH features and cluster them."""
    hyperparameters = {
        "n_clusters": n_clusters,
        "linkage": linkage,
        "weight_transform": weight_transform,
        "feature_presence_weight": feature_presence_weight,
        "feature_scaler": feature_scaler,
    }
    print_hyperparameters(
        "iBMH feature and clustering hyperparameters", hyperparameters
    )

    adjacency_dir, simplex_dir = work_dir / "adjacency", work_dir / "simplex"
    for directory in (adjacency_dir, simplex_dir):
        directory.mkdir(parents=True, exist_ok=True)
        for old_file in directory.glob("*"):
            if old_file.is_file():
                old_file.unlink()
    for index, graph in enumerate(graphs):
        pd.DataFrame(graph).to_csv(adjacency_dir / f"graph_{index:04d}.csv",
                                   header=False, index=False)

    step03 = _load_step("03_csv_to_simplex_tree.py", "gcmag_step03")
    step04 = _load_step("04_simplex_tree_to_persistence_diagram.py", "gcmag_step04")
    print("Computing internal blurred magnitude homology simplex trees...")
    status = step03.csv_to_simplex_tree(
        str(adjacency_dir), "graph_", str(simplex_dir),
        adjacency_matrix_processing_function=step03.get_weight_transform(
            weight_transform
        ),
    )
    failures = [item["filename"] for item in status.values() if item["status"] != "success"]
    if failures:
        raise RuntimeError(f"Simplex-tree construction failed for: {failures[:5]}")
    print("Computing persistence diagrams...")
    gudhi_trees, _, diagrams = step04.run_persistent_homology_analysis(str(simplex_dir))
    features = _diagram_features(gudhi_trees, diagrams, graphs[0].shape[0])
    if feature_scaler == "standard":
        features = StandardScaler().fit_transform(features)
    elif feature_scaler != "none":
        raise ValueError(f"Unsupported feature scaler: {feature_scaler}")
    # Structural pair support is stable across coefficient draws; emphasize it
    # over the noisier interval summaries while retaining both feature types.
    features[:, 0::4] *= feature_presence_weight
    print(f"Clustering {len(graphs)} pair-indexed iBMH feature vectors...")
    labels = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=linkage,
    ).fit_predict(features)
    distances = np.linalg.norm(features[:, None, :] - features[None, :, :], axis=2)
    work_dir.mkdir(parents=True, exist_ok=True)
    np.save(work_dir / "ibmh_feature_distances.npy", distances)
    return labels, distances


def save_evaluation(metadata: pd.DataFrame, predicted: np.ndarray,
                    labels_path: Path, metrics_path: Path) -> dict[str, float]:
    truth = metadata["cluster_id"].to_numpy()
    metrics = {
        "adjusted_rand_index": float(adjusted_rand_score(truth, predicted)),
        "normalized_mutual_information": float(normalized_mutual_info_score(truth, predicted)),
    }
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"dataset_id": metadata["dataset_id"], "cluster_id": truth,
                  "predicted_cluster": predicted}).to_csv(labels_path, index=False)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Adjusted Rand Index: {metrics['adjusted_rand_index']:.4f}")
    print(f"Normalized Mutual Information: {metrics['normalized_mutual_information']:.4f}")
    return metrics
