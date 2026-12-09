"""Cluster the planted weighted DAGs with GCMag."""

import argparse

import pandas as pd

from demo_utils import (
    EXAMPLE_DIR,
    cluster_weighted_graphs,
    edge_frame_to_adjacency,
    print_hyperparameters,
    save_evaluation,
    save_hyperparameters,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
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

    hyperparameters = {
        "n_clusters": args.n_clusters,
        "linkage": args.linkage,
        "weight_transform": args.weight_transform,
        "feature_presence_weight": args.feature_presence_weight,
        "feature_scaler": args.feature_scaler,
    }
    print_hyperparameters("Oracle demo hyperparameters", hyperparameters)
    save_hyperparameters(
        hyperparameters,
        EXAMPLE_DIR / "results" / "oracle_hyperparameters.json",
    )

    metadata = pd.read_csv(EXAMPLE_DIR / "metadata.csv")
    if metadata.empty:
        raise RuntimeError("metadata.csv is empty; run generate.py first")
    graphs = []
    for index, row in metadata.iterrows():
        graphs.append(
            edge_frame_to_adjacency(
                pd.read_csv(EXAMPLE_DIR / row.true_graph_path), int(row.n_vars)
            )
        )
        if (index + 1) % 25 == 0:
            print(f"Loaded {index + 1}/{len(metadata)} planted DAGs")
    labels, _ = cluster_weighted_graphs(
        graphs,
        EXAMPLE_DIR / "results" / "oracle_work",
        **hyperparameters,
    )
    save_evaluation(metadata, labels, EXAMPLE_DIR / "results" / "oracle_labels.csv",
                    EXAMPLE_DIR / "results" / "oracle_metrics.json")


if __name__ == "__main__":
    main()
