"""Recover DAGs with DirectLiNGAM and cluster them with GCMag."""

import argparse

import numpy as np
import pandas as pd

from demo_utils import (
    EXAMPLE_DIR,
    cluster_weighted_graphs,
    print_hyperparameters,
    save_evaluation,
    save_hyperparameters,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edge-threshold", type=float, default=0.05)
    parser.add_argument("--lingam-random-state", type=int, default=42)
    parser.add_argument("--n-clusters", type=int, default=5)
    parser.add_argument(
        "--linkage",
        choices=["ward", "complete", "average", "single"],
        default="ward",
    )
    parser.add_argument(
        "--weight-transform",
        choices=["identity", "none", "raw", "neglogabs"],
        default="neglogabs",
    )
    parser.add_argument("--feature-presence-weight", type=float, default=10.0)
    parser.add_argument(
        "--feature-scaler", choices=["standard", "none"], default="standard"
    )
    args = parser.parse_args()
    try:
        from lingam import DirectLiNGAM
    except ImportError as exc:
        raise SystemExit("DirectLiNGAM requires 'lingam'. Install it with: pip install lingam") from exc

    hyperparameters = {
        "edge_threshold": args.edge_threshold,
        "lingam_random_state": args.lingam_random_state,
        "n_clusters": args.n_clusters,
        "linkage": args.linkage,
        "weight_transform": args.weight_transform,
        "feature_presence_weight": args.feature_presence_weight,
        "feature_scaler": args.feature_scaler,
    }
    print_hyperparameters("Causal demo hyperparameters", hyperparameters)
    save_hyperparameters(
        hyperparameters,
        EXAMPLE_DIR / "results" / "causal_hyperparameters.json",
    )

    metadata = pd.read_csv(EXAMPLE_DIR / "metadata.csv")
    if metadata.empty:
        raise RuntimeError("metadata.csv is empty; run generate.py first")
    graphs: list[np.ndarray] = []
    for index, row in metadata.iterrows():
        data = pd.read_csv(EXAMPLE_DIR / row.data_path).to_numpy(dtype=float)
        model = DirectLiNGAM(random_state=args.lingam_random_state)
        model.fit(data)
        # LiNGAM stores B[target, source] for x = Bx + e; GCMag expects [source, target].
        graph = np.abs(np.asarray(model.adjacency_matrix_, dtype=float).T)
        graph[graph <= args.edge_threshold] = 0.0
        graphs.append(graph)
        if (index + 1) % 10 == 0:
            print(f"Recovered {index + 1}/{len(metadata)} DAGs")
    clustering_hyperparameters = {
        key: hyperparameters[key]
        for key in (
            "n_clusters",
            "linkage",
            "weight_transform",
            "feature_presence_weight",
            "feature_scaler",
        )
    }
    labels, _ = cluster_weighted_graphs(
        graphs,
        EXAMPLE_DIR / "results" / "causal_work",
        **clustering_hyperparameters,
    )
    save_evaluation(metadata, labels, EXAMPLE_DIR / "results" / "causal_labels.csv",
                    EXAMPLE_DIR / "results" / "causal_metrics.json")


if __name__ == "__main__":
    main()
