import argparse
import pandas as pd
from gcmag_shared_scores import shared_rankings
import importlib.util
import json
from pathlib import Path

import numpy as np

from config import (
    CLUSTER_PROFILES_DIR,
    CLUSTERING_DIR,
    CLUSTERING_LABELS_NPY_FILENAME,
    CLUSTERING_MEDOIDS_JSON_FILENAME,
    MATCHING_RANKINGS_DIR,
    OT_MATCHING_RANKINGS_FILENAME,
)


def load_clustering_module():
    module_path = Path(__file__).with_name("06_OT_distance_to_clustering.py")
    spec = importlib.util.spec_from_file_location("ot_distance_to_clustering", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--shared-scores', action='store_true')
    parser.add_argument('--tau', type=float, help='shared-score cost scale (default: weighted median)')
    args = parser.parse_args()
    if args.tau is not None and not args.shared_scores:
        parser.error('--tau requires --shared-scores')
    clustering_module = load_clustering_module()

    clusters_path = Path(CLUSTERING_DIR) / CLUSTERING_LABELS_NPY_FILENAME
    medoids_path = Path(CLUSTERING_DIR) / CLUSTERING_MEDOIDS_JSON_FILENAME
    ranking_csv_path = Path(MATCHING_RANKINGS_DIR) / OT_MATCHING_RANKINGS_FILENAME

    clusters = np.load(clusters_path)
    if args.shared_scores:
        matches = pd.read_csv(Path(MATCHING_RANKINGS_DIR) / 'shared_matches.csv', float_precision="round_trip")
        tau, scores = shared_rankings(matches, clusters, args.tau)
        out = Path(CLUSTER_PROFILES_DIR) / 'shared_rankings.csv'
        out.parent.mkdir(parents=True, exist_ok=True)
        scores.assign(tau=tau).to_csv(out, index=False)
        print(f'Saved shared-score rankings to {out} (tau={tau:.9g})')

    with medoids_path.open("r", encoding="utf-8") as file:
        medoid_dict = {int(key): int(value) for key, value in json.load(file).items()}

    vertex_symbols = clustering_module.load_vertex_symbols()
    clustering_module.build_and_save_cluster_profiles_from_topk_csv(
        ranking_csv_path,
        clusters=clusters,
        medoid_dict=medoid_dict,
        vertex_symbols=vertex_symbols,
    )


if __name__ == "__main__":
    main()
