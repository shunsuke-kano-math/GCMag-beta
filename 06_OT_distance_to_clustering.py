import json
import os
import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.express as px
import umap.umap_ as umap
from sklearn.cluster import DBSCAN
from sklearn.manifold import MDS

from config import (
    CLUSTER_PROFILES_DIR,
    CLUSTERING_DIR,
    CLUSTERING_HTML_FILENAME,
    CLUSTERING_JSON_FILENAME,
    CLUSTERING_LABELS_NPY_FILENAME,
    CLUSTERING_MEDOIDS_CSV_FILENAME,
    CLUSTERING_MEDOIDS_JSON_FILENAME,
    CLUSTERING_POINTS_CSV_FILENAME,
    CLUSTERING_SUMMARY_TXT_FILENAME,
    DBSCAN_EPS,
    DBSCAN_MIN_SAMPLES,
    DEBUG,
    LABEL_PATH,
    MATCHING_RANKINGS_DIR,
    MDS_N_COMPONENTS,
    MDS_RANDOM_STATE,
    OT_DISTANCE_DIR,
    OT_DISTANCE_OUTPUT_FILENAME,
    OT_GAMMA_THRESHOLD,
    OT_MATCHING_RANKINGS_FILENAME,
    OT_RANK_BY,
    OT_TOP_K_MATCHES,
    PLOT_HEIGHT,
    PLOT_WIDTH,
    UMAP_N_NEIGHBORS,
    UMAP_RANDOM_STATE,
)

if not DEBUG:
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    os.environ["KMP_WARNINGS"] = "0"
    os.environ["KMP_AFFINITY"] = "none"


def load_distance_matrix(data_directory=OT_DISTANCE_DIR):
    latest_file_path = os.path.join(data_directory, OT_DISTANCE_OUTPUT_FILENAME)
    distance_matrix = np.load(latest_file_path)
    print(f"Loaded OT distance matrix: {distance_matrix.shape}")
    return distance_matrix


def prepare_csv_indices(distance_matrix):
    num_csvs = distance_matrix.shape[0]
    csv_indices = np.arange(num_csvs)
    print(f"Processing: {num_csvs} matrices")
    return csv_indices


def perform_mds_reduction(distance_matrix, n_components=MDS_N_COMPONENTS, random_state=MDS_RANDOM_STATE):
    if n_components is None:
        print("MDS: Skipped (applying UMAP directly)")
        return None

    effective_components = min(int(n_components), max(1, distance_matrix.shape[0] - 1))
    mds = MDS(n_components=effective_components, dissimilarity="precomputed", random_state=random_state, n_init=4)
    mds_coords = mds.fit_transform(distance_matrix)
    print(f"MDS: Embedded {distance_matrix.shape[0]} points in {effective_components}D using OT distances")
    return mds_coords


def perform_umap_reduction(data, n_neighbors=UMAP_N_NEIGHBORS, random_state=UMAP_RANDOM_STATE, metric="euclidean"):
    effective_neighbors = min(int(n_neighbors), max(2, data.shape[0] - 1))
    reducer = umap.UMAP(
        n_neighbors=effective_neighbors,
        n_components=2,
        random_state=random_state,
        metric=metric,
    )
    umap_coords = reducer.fit_transform(data)
    print(f"UMAP: Reduced {data.shape[0]} points to 2D")
    return umap_coords


def perform_dbscan_clustering(umap_coords, eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES):
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    clusters = dbscan.fit_predict(umap_coords)
    print(f"DBSCAN clustering: eps={eps}, min_samples={min_samples}")
    return clusters


def analyze_clustering_results(clusters):
    unique_labels = set(clusters)
    n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
    n_noise = list(clusters).count(-1)
    print(f"Clusters: {n_clusters}")
    print(f"Noise points: {n_noise}")
    return n_clusters, n_noise


def create_cluster_dictionary(clusters):
    cluster_dict = {}
    for cluster in np.unique(clusters):
        if cluster == -1:
            cluster_dict["Noise"] = np.where(clusters == cluster)[0]
        else:
            cluster_dict[f"Cluster {cluster}"] = np.where(clusters == cluster)[0]
    return cluster_dict


def create_results_dataframe(umap_coords, clusters, csv_indices):
    cluster_labels = ["Noise" if label == -1 else f"Cluster {label}" for label in clusters]

    return pd.DataFrame(
        {
            "UMAP1": umap_coords[:, 0],
            "UMAP2": umap_coords[:, 1],
            "Cluster": cluster_labels,
            "ClusterId": clusters,
            "Index": csv_indices,
        }
    )


def create_interactive_plot(df, width=PLOT_WIDTH, height=PLOT_HEIGHT):
    custom_colors = px.colors.qualitative.Dark24

    fig = px.scatter(
        df,
        x="UMAP1",
        y="UMAP2",
        color="Cluster",
        title="UMAP + DBSCAN Clustering",
        labels={"UMAP1": "UMAP Dimension 1", "UMAP2": "UMAP Dimension 2"},
        hover_data={"UMAP1": False, "UMAP2": False, "Cluster": True, "ClusterId": True, "Index": True},
        color_discrete_sequence=custom_colors,
        width=width,
        height=height,
    )
    fig.update_traces(marker=dict(size=5))
    return fig


def compute_cluster_medoids(distance_matrix, clusters, include_noise=False):
    clusters = np.asarray(clusters)
    labels = np.unique(clusters)
    if not include_noise:
        labels = labels[labels != -1]

    rows = []
    medoid_dict = {}

    for cluster_id in labels:
        indices = np.where(clusters == cluster_id)[0]
        if len(indices) == 0:
            continue

        if len(indices) == 1:
            medoid = int(indices[0])
            row = {
                "cluster": int(cluster_id),
                "size": 1,
                "medoid_index": medoid,
                "intra_sum": 0.0,
                "intra_mean": 0.0,
                "intra_max": 0.0,
            }
            rows.append(row)
            medoid_dict[int(cluster_id)] = medoid
            continue

        cluster_distances = distance_matrix[np.ix_(indices, indices)]
        row_sums = cluster_distances.sum(axis=1)
        medoid_position = int(np.argmin(row_sums))
        medoid = int(indices[medoid_position])

        rows.append(
            {
                "cluster": int(cluster_id),
                "size": int(len(indices)),
                "medoid_index": medoid,
                "intra_sum": float(row_sums[medoid_position]),
                "intra_mean": float(row_sums[medoid_position] / (len(indices) - 1)),
                "intra_max": float(cluster_distances[medoid_position].max()),
            }
        )
        medoid_dict[int(cluster_id)] = medoid

    medoid_df = pd.DataFrame(rows)
    if not medoid_df.empty:
        medoid_df = medoid_df.sort_values(["cluster"]).reset_index(drop=True)
    return medoid_df, medoid_dict


def load_vertex_symbols(label_file_path=LABEL_PATH):
    path = Path(label_file_path)
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def edge_label(source, target, vertex_symbols=None):
    source = int(source)
    target = int(target)
    if vertex_symbols is None:
        return f"{source}->{target}"
    return f"{vertex_symbols[source]}->{vertex_symbols[target]}"


def orient_rows_as_medoid(df_pair, medoid, member):
    if df_pair.empty:
        return df_pair

    case_a = df_pair[(df_pair["i"] == medoid) & (df_pair["j"] == member)].copy()
    case_b = df_pair[(df_pair["i"] == member) & (df_pair["j"] == medoid)].copy()

    if not case_b.empty:
        case_b.loc[:, "i"] = medoid
        case_b.loc[:, "j"] = member
        for left, right in [
            ("p1_birth", "p2_birth"),
            ("p1_death", "p2_death"),
            ("p1_s", "p2_s"),
            ("p1_t", "p2_t"),
            ("p1_q", "p2_q"),
            ("p1_weight", "p2_weight"),
        ]:
            if left in case_b.columns and right in case_b.columns:
                tmp = case_b[left].copy()
                case_b[left] = case_b[right]
                case_b[right] = tmp

    return pd.concat([case_a, case_b], ignore_index=True)


def build_and_save_cluster_profiles_from_topk_csv(
    topk_csv_path,
    clusters,
    medoid_dict,
    vertex_symbols=None,
    output_dir=CLUSTER_PROFILES_DIR,
    gamma_threshold=OT_GAMMA_THRESHOLD,
    top_n_per_pair=OT_TOP_K_MATCHES,
    rank=OT_RANK_BY,
    include_noise=False,
):
    topk_csv_path = Path(topk_csv_path)
    if not topk_csv_path.exists():
        print(f"Cluster profiles skipped: ranking CSV not found: {topk_csv_path}")
        return {}

    df = pd.read_csv(topk_csv_path)
    if df.empty:
        print("Cluster profiles skipped: ranking CSV is empty.")
        return {}

    if "rank" in df.columns and top_n_per_pair is not None:
        df = df[df["rank"] <= int(top_n_per_pair)]
    if "rank_by" in df.columns and rank is not None:
        df = df[df["rank_by"] == rank]
    if gamma_threshold is not None and "gamma" in df.columns:
        df = df[df["gamma"] >= float(gamma_threshold)]

    if df.empty:
        print("Cluster profiles skipped: no rows after filtering.")
        return {}

    clusters = np.asarray(clusters)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    cluster_tables = {}
    cluster_ids = sorted([int(c) for c in medoid_dict.keys() if include_noise or int(c) != -1])

    for cluster_id in cluster_ids:
        medoid = int(medoid_dict[cluster_id])
        members = np.where(clusters == cluster_id)[0].astype(int).tolist()
        members = [member for member in members if member != medoid]
        if not members:
            continue

        rows = []
        for member in members:
            df_pair = df[((df["i"] == medoid) & (df["j"] == member)) | ((df["i"] == member) & (df["j"] == medoid))]
            df_pair = orient_rows_as_medoid(df_pair, medoid, member)
            if df_pair.empty:
                continue

            df_pair = df_pair.copy()
            df_pair["cluster"] = cluster_id
            df_pair["medoid_id"] = medoid
            df_pair["member_id"] = member
            df_pair["med_edge"] = [
                edge_label(source, target, vertex_symbols) for source, target in zip(df_pair["p1_s"], df_pair["p1_t"])
            ]
            df_pair["mem_edge"] = [
                edge_label(source, target, vertex_symbols) for source, target in zip(df_pair["p2_s"], df_pair["p2_t"])
            ]
            df_pair["is_same_edge"] = df_pair["med_edge"] == df_pair["mem_edge"]
            df_pair["is_flipped"] = (df_pair["p1_s"] == df_pair["p2_t"]) & (df_pair["p1_t"] == df_pair["p2_s"])
            rows.append(df_pair)

        if not rows:
            continue

        cluster_df = pd.concat(rows, ignore_index=True)
        group = cluster_df.groupby(["med_edge", "mem_edge"], dropna=False)
        members_list = group["member_id"].apply(lambda values: sorted(set(int(v) for v in values.tolist())))
        n_members = members_list.apply(len)
        n_cluster_members = max(1, len(members))

        table = pd.DataFrame(
            {
                "cluster": cluster_id,
                "med_edge": [key[0] for key in members_list.index],
                "mem_edge": [key[1] for key in members_list.index],
                "weighted_freq": (n_members / float(n_cluster_members)).values,
                "n_members": n_members.values,
                "mean_gamma": group["gamma"].mean().values,
                "mean_cost_sq": group["cost_sq"].mean().values,
                "mean_cost": group["cost"].mean().values if "cost" in cluster_df.columns else np.nan,
                "mean_contrib_sq": group["contrib_sq"].mean().values,
                "sum_contrib_sq": group["contrib_sq"].sum().values,
                "is_same_edge": group["is_same_edge"].max().values,
                "is_flipped": group["is_flipped"].max().values,
                "members_example": members_list.apply(lambda values: ",".join(map(str, values[:10]))).values,
            }
        )
        table["score_balanced"] = table["weighted_freq"] * table["mean_contrib_sq"]
        table = table.sort_values(["weighted_freq", "mean_contrib_sq"], ascending=[False, False]).reset_index(drop=True)

        csv_path = output_path / f"cluster_{cluster_id:02d}_match_freq_OT.csv"
        table.to_csv(csv_path, index=False, encoding="utf-8-sig")
        cluster_tables[cluster_id] = table

    print(f"Cluster profiles saved: {len(cluster_tables)} table(s) in {output_path}")
    return cluster_tables


def print_cluster_ranking(ranking_dir, cluster_id, sort_by="score_balanced", top=20, cols=None):
    path = Path(ranking_dir) / f"cluster_{int(cluster_id):02d}_match_freq_OT.csv"
    if not path.exists():
        raise FileNotFoundError(f"ranking file not found: {path}")

    df = pd.read_csv(path)
    if df.empty:
        print(f"[info] cluster {cluster_id}: empty.")
        return
    if sort_by not in df.columns:
        raise ValueError(f"sort_by='{sort_by}' not in columns: {list(df.columns)}")

    df = df.sort_values(sort_by, ascending=False).head(int(top))
    if cols is None:
        default_cols = [
            "med_edge",
            "mem_edge",
            "weighted_freq",
            "n_members",
            "mean_gamma",
            "mean_cost",
            "mean_contrib_sq",
            "score_balanced",
            "is_same_edge",
            "is_flipped",
            "members_example",
        ]
        cols = [column for column in default_cols if column in df.columns]

    print(f"\n=== Cluster {int(cluster_id)} | top {top} by '{sort_by}' ===")
    print(df[cols].to_string(index=False))


def print_all_clusters_top(ranking_dir, cluster_ids: Iterable[int], sort_by="score_balanced", top_each=10, cols=None):
    for cluster_id in cluster_ids:
        print_cluster_ranking(ranking_dir, cluster_id, sort_by=sort_by, top=top_each, cols=cols)


def save_clustering_results(cluster_dict, fig, df, clusters, medoid_df, medoid_dict, output_dir=CLUSTERING_DIR):
    os.makedirs(output_dir, exist_ok=True)

    cluster_dict_serializable = {
        key: value.tolist() if hasattr(value, "tolist") else value for key, value in cluster_dict.items()
    }

    json_path = os.path.join(output_dir, CLUSTERING_JSON_FILENAME)
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(cluster_dict_serializable, file, indent=2, ensure_ascii=False)

    html_path = os.path.join(output_dir, CLUSTERING_HTML_FILENAME)
    fig.write_html(html_path)

    points_csv_path = os.path.join(output_dir, CLUSTERING_POINTS_CSV_FILENAME)
    df.to_csv(points_csv_path, index=False)

    clusters_path = os.path.join(output_dir, CLUSTERING_LABELS_NPY_FILENAME)
    np.save(clusters_path, np.asarray(clusters))

    medoids_csv_path = os.path.join(output_dir, CLUSTERING_MEDOIDS_CSV_FILENAME)
    medoid_df.to_csv(medoids_csv_path, index=False)

    medoids_json_path = os.path.join(output_dir, CLUSTERING_MEDOIDS_JSON_FILENAME)
    with open(medoids_json_path, "w", encoding="utf-8") as file:
        json.dump({str(key): int(value) for key, value in medoid_dict.items()}, file, indent=2, ensure_ascii=False)

    summary_path = os.path.join(output_dir, CLUSTERING_SUMMARY_TXT_FILENAME)
    with open(summary_path, "w", encoding="utf-8") as file:
        file.write("Cluster -> member indices\n")
        for key, value in cluster_dict_serializable.items():
            file.write(f"{key}: {value}\n")
        file.write("\nMedoids\n")
        file.write(medoid_df.to_string(index=False))
        file.write("\n")

    print(f"Saved clustering results to: {output_dir}")
    return json_path, html_path


if __name__ == "__main__":
    print("=== Clustering Analysis ===")

    distance_matrix = load_distance_matrix()
    csv_indices = prepare_csv_indices(distance_matrix)
    mds_coords = perform_mds_reduction(distance_matrix)

    if mds_coords is not None:
        umap_coords = perform_umap_reduction(mds_coords, metric="euclidean")
    else:
        umap_coords = perform_umap_reduction(distance_matrix, metric="precomputed")

    clusters = perform_dbscan_clustering(umap_coords)
    analyze_clustering_results(clusters)

    cluster_dict = create_cluster_dictionary(clusters)
    df = create_results_dataframe(umap_coords, clusters, csv_indices)
    fig = create_interactive_plot(df)

    medoid_df, medoid_dict = compute_cluster_medoids(distance_matrix, clusters, include_noise=False)
    print("\nMedoids:")
    print(medoid_df if not medoid_df.empty else "[none]")

    save_clustering_results(cluster_dict, fig, df, clusters, medoid_df, medoid_dict)

    print("\nComplete!")
