"""Generate a fresh six-template cohort and cluster it with the local GCMag core."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score
import umap


DEMO = Path(__file__).resolve().parent
CORE = DEMO.parent.parent
SIMILARITIES = (0.2, 0.7, 1.0)


def generate_inputs(out, templates, count, samples, seed):
    rng = np.random.default_rng(seed)
    directory = out / "first_input" / "dataset"
    directory.mkdir(parents=True)
    names = [f"X{i}" for i in range(10)]
    (directory.parent / "label.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    classes = {}
    for template in templates:
        for _ in range(count):
            weights = np.zeros((10, 10))
            for u, v in template["edges"]:
                weights[u, v] = rng.uniform(0.6, 1.0)
            observations = rng.laplace(size=(samples, 10))
            for v in range(10):
                parents = np.flatnonzero(weights[:, v])
                if parents.size:
                    observations[:, v] += observations[:, parents] @ weights[parents, v]
            observations -= observations.mean(axis=0)
            observations /= np.maximum(observations.std(axis=0), 1e-12)
            graph_id = len(classes)
            pd.DataFrame(observations, columns=names).to_csv(directory / f"dataset_{graph_id}.csv", index=False)
            classes[graph_id] = template["id"]
    return classes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for inputs and results")
    parser.add_argument("--n-per-template", type=int, default=50)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstraps", type=int, default=100)
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()
    if args.n_per_template < 1 or args.n_samples < 30 or args.bootstraps < 1 or args.n_jobs == 0 or args.seed < 0:
        parser.error("Choose positive counts, at least 30 observations, a nonnegative seed and nonzero n-jobs.")

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    templates = json.loads((DEMO / "results.json").read_text(encoding="utf-8"))["templates"]
    classes = generate_inputs(out, templates, args.n_per_template, args.n_samples, args.seed)
    env = dict(os.environ, GCMAG_N_JOBS=str(args.n_jobs), GCMAG_LINGAM_BACKEND="reference")

    def step(script, *options):
        subprocess.run([sys.executable, CORE / script, *options], cwd=out, env=env, check=True)

    step("00_data_to_stddata.py", "--method", "none")
    step("01_stddata_to_adjacency_matrix.py")
    step("02_adjacency_matrix_to_reachability_matrix.py", "--method", "bootstrap",
         "--n-bootstraps", str(args.bootstraps), "--min-effect", "0.01", "--random-state", "0",
         "--n-jobs", str(args.n_jobs))
    step("03_csv_to_simplex_tree.py", "--input-dir", "intermediate/01_adjacency_matrix",
         "--pattern", "adjacency_matrix", "--weight-transform", "neglogabs", "--transpose-adjacency-matrix")
    step("04_simplex_tree_to_persistence_diagram.py")

    points = []
    summaries = []
    ot = out / "intermediate" / "05_OT_distance"
    for s in SIMILARITIES:
        matrix = np.full((10, 10), s)
        np.fill_diagonal(matrix, 1.0)
        matrix_path = out / f"similarity_{s:g}.csv"
        np.savetxt(matrix_path, matrix, delimiter=",")
        step("05_persistence_diagram_to_OT_distance.py", "--infinity-allow", "true",
             "--label-lambda", "1", "--similarity-matrix", matrix_path)
        distances = np.load(ot / "latest_OT_distance.npy")
        graphs = json.loads((ot / "graph_index.json").read_text(encoding="utf-8"))
        ids = [g["graph_id"] for g in graphs]
        if len(ids) != len(classes) or set(ids) != set(classes) or distances.shape != (len(ids), len(ids)):
            raise ValueError("The OT matrix and generated cohort do not contain the same graphs.")
        coords = umap.UMAP(metric="precomputed", n_neighbors=min(10, len(ids)-1),
                           min_dist=0.1, random_state=40).fit_transform(distances)
        labels = DBSCAN(eps=0.4, min_samples=3).fit_predict(coords)
        truth = [classes[i] for i in ids]
        points.append(pd.DataFrame({"s": s, "dataset_id": [f"dataset_{i}" for i in ids],
                                    "template_id": truth, "UMAP1": coords[:, 0], "UMAP2": coords[:, 1],
                                    "predicted_cluster": labels}))
        summaries.append({"s": s, "ari": adjusted_rand_score(truth, labels),
                          "n_clusters": len(set(labels) - {-1}), "n_noise": int((labels == -1).sum())})
    pd.concat(points, ignore_index=True).to_csv(out / "points.csv", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
