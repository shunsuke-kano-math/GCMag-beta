"""Generate five families of linear non-Gaussian causal models."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from demo_utils import print_hyperparameters, save_hyperparameters


TEMPLATES: dict[str, list[tuple[int, int]]] = {
    "C0_chain": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9)],
    "C1_star": [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 8), (0, 9)],
    "C2_two_modules": [(0, 1), (1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8), (8, 9)],
    "C3_diamond_chain": [(0, 2), (1, 2), (2, 3), (2, 4), (3, 5), (4, 5), (5, 6), (5, 7), (6, 8), (7, 8), (8, 9)],
    "C4_layered_dense": [(0, 3), (0, 4), (0, 5), (1, 3), (1, 4), (1, 5), (2, 3), (2, 4), (2, 5), (3, 6), (3, 7), (4, 6), (4, 7), (5, 6), (5, 7), (6, 8), (6, 9), (7, 8), (7, 9)],
}


def simulate_linear_sem(
    edges: list[tuple[int, int]], n_samples: int = 1000, n_vars: int = 10,
    rng: np.random.Generator | None = None, coef_low: float = 0.7,
    coef_high: float = 1.2, weak_extra_edge_prob: float = 0.0,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate X_j = sum_i W[i,j] X_i + e_j with Laplace noise."""
    rng = np.random.default_rng() if rng is None else rng
    W = np.zeros((n_vars, n_vars))
    for source, target in edges:
        W[source, target] = rng.uniform(coef_low, coef_high)
    if weak_extra_edge_prob > 0:
        existing = set(edges)
        for source in range(n_vars):
            for target in range(source + 1, n_vars):
                if (source, target) not in existing and rng.random() < weak_extra_edge_prob:
                    W[source, target] = rng.uniform(0.08, 0.18)

    errors = rng.laplace(0.0, 1.0, size=(n_samples, n_vars))
    X = np.zeros_like(errors)
    for target in range(n_vars):
        parents = np.flatnonzero(W[:, target])
        X[:, target] = errors[:, target]
        if parents.size:
            X[:, target] += X[:, parents] @ W[parents, target]
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    return pd.DataFrame(X, columns=[f"X{i}" for i in range(n_vars)]), W


def generate_collection(
    out_dir: Path,
    n_samples: int,
    n_per_cluster: int,
    seed: int,
    coef_low: float,
    coef_high: float,
    weak_extra_edge_prob: float,
) -> None:
    data_dir, graph_dir = out_dir / "data", out_dir / "true_graphs"
    template_dir, results_dir = out_dir / "template_graphs", out_dir / "results"
    for directory in (data_dir, graph_dir, template_dir, results_dir):
        directory.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for cluster_id, (name, edges) in enumerate(TEMPLATES.items()):
        pd.DataFrame(edges, columns=["source", "target"]).to_csv(
            template_dir / f"{name}_edges.csv", index=False)
        for replicate in range(n_per_cluster):
            dataset_id = f"{name}_{replicate:03d}"
            data, W = simulate_linear_sem(
                edges,
                n_samples,
                10,
                rng,
                coef_low=coef_low,
                coef_high=coef_high,
                weak_extra_edge_prob=weak_extra_edge_prob,
            )
            data_path = data_dir / f"{dataset_id}.csv"
            graph_path = graph_dir / f"{dataset_id}_edges.csv"
            data.to_csv(data_path, index=False)
            source, target = np.nonzero(W)
            pd.DataFrame({"source": source, "target": target,
                          "weight": W[source, target]}).to_csv(graph_path, index=False)
            rows.append({"dataset_id": dataset_id, "cluster_id": cluster_id,
                         "template": name, "n_samples": n_samples, "n_vars": 10,
                         "true_graph_path": graph_path.relative_to(out_dir).as_posix(),
                         "data_path": data_path.relative_to(out_dir).as_posix()})
        print(f"Generated {n_per_cluster} datasets for {name}")
    pd.DataFrame(rows).to_csv(out_dir / "metadata.csv", index=False)
    print(f"Generated {len(rows)} datasets in {out_dir}")


def main() -> None:
    default_out = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=default_out)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--n-per-cluster", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--coef-low", type=float, default=0.7)
    parser.add_argument("--coef-high", type=float, default=1.2)
    parser.add_argument("--weak-extra-edge-prob", type=float, default=0.0)
    args = parser.parse_args()
    if not 0 <= args.weak_extra_edge_prob <= 1:
        parser.error("--weak-extra-edge-prob must be between 0 and 1")
    if args.coef_low >= args.coef_high:
        parser.error("--coef-low must be less than --coef-high")

    out_dir = args.out_dir.resolve()
    hyperparameters = {
        "n_samples": args.n_samples,
        "n_per_cluster": args.n_per_cluster,
        "seed": args.seed,
        "coef_low": args.coef_low,
        "coef_high": args.coef_high,
        "weak_extra_edge_prob": args.weak_extra_edge_prob,
        "n_templates": len(TEMPLATES),
        "n_vars": 10,
    }
    print_hyperparameters("Generation hyperparameters", hyperparameters)
    save_hyperparameters(
        hyperparameters,
        out_dir / "results" / "generation_hyperparameters.json",
    )
    generate_collection(
        out_dir,
        args.n_samples,
        args.n_per_cluster,
        args.seed,
        args.coef_low,
        args.coef_high,
        args.weak_extra_edge_prob,
    )


if __name__ == "__main__":
    main()
