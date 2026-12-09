import os

import numpy as np

# ========================================
# Project Metadata
# ========================================
PROJECT_NAME = "Graph Clustering via internal Blurred Magnitude Homology"
PROJECT_SHORT_NAME = "GCMag"

# ==============================
# Input / preprocessing settings
# ==============================
# If True, transpose the adjacency matrix to follow the transition matrix convention
# (edge 1->2 is represented by [[0,0],[1,0]])
# If False, use the standard adjacency matrix format
# (edge 1->2 is represented by [[0,1],[0,0]])
TRANSPOSE_ADJACENCY_MATRIX = False


# ========================================
# Debug Settings
# ========================================
DEBUG = False  # True: verbose output, False: minimal output

# ========================================
# Parallelism
# ========================================
# Worker processes for the embarrassingly parallel steps (01/02 per dataset,
# 03/04 per graph, 05 per row of the OT distance matrix). Uses joblib.
# - 1: run sequentially in this process (deterministic, easiest to debug)
# - -1: use all CPU cores; -2 leaves one core free for other work
# The environment variable GCMAG_N_JOBS overrides this value.
N_JOBS = int(os.environ.get("GCMAG_N_JOBS", -1))

# ========================================
# Directory Paths
# ========================================
INPUT_DIR = "./first_input"
INTERMEDIATE_DIR = "./intermediate"

# First input files
WEIGHTED_GRAPH_DIR = f"{INPUT_DIR}/weighted_graph"
DATASET_DIR = f"{INPUT_DIR}/dataset"
SIMILARITY_MATRIX_DIR = f"{INPUT_DIR}/similarity_matrices"
# Backward-compatible single-matrix location, used when the directory has no
# CSV inputs. A single CSV in SIMILARITY_MATRIX_DIR is also shared automatically.
SIMILARITY_MATRIX_PATH = f"{INPUT_DIR}/similarity_matrix.csv"
# Resolved manual matrices and pooled correlations written by the causal wrapper.
CAUSAL_SIMILARITY_DIR = f"{INTERMEDIATE_DIR}/05_similarity_matrices"
LABEL_PATH = f"{INPUT_DIR}/label.txt"

# Intermediate output directories
STD_DATASET_DIR = f"{INTERMEDIATE_DIR}/00_std_dataset"
ADJACENCY_MATRIX_DIR = f"{INTERMEDIATE_DIR}/01_adjacency_matrix"
REACHABILITY_MATRIX_DIR = f"{INTERMEDIATE_DIR}/02_reachability_matrix"
SIMPLEX_TREE_DIR = f"{INTERMEDIATE_DIR}/03_simplex_tree"
SIMPLEX_MANIFEST_FILENAME = "manifest.json"
PERSISTENCE_DIAGRAM_DIR = f"{INTERMEDIATE_DIR}/04_persistence_diagram"
OT_DISTANCE_DIR = f"{INTERMEDIATE_DIR}/05_OT_distance"
MATCHING_RANKINGS_DIR = f"{INTERMEDIATE_DIR}/05_matching_rankings"
CLUSTERING_DIR = f"{INTERMEDIATE_DIR}/06_clustering"
CLUSTER_PROFILES_DIR = f"{INTERMEDIATE_DIR}/07_cluster_profiles"
DIAGRAM_PLOTS_DIR = f"{INTERMEDIATE_DIR}/08_diagram_plots"
CAUSAL_GRAPH_DIR = f"{INTERMEDIATE_DIR}/09_causal_graph"

# ========================================
# 00: Data to Standardized Data Parameters
# ========================================
DATASET_PATTERN = "dataset"
STD_DATASET_PATTERN = "std_dataset"

# Standardization is intentionally no-op until the project standard is fixed.
# Set to "zscore" to use column-wise standard score normalization.
STANDARDIZATION_METHOD = "none"

# ========================================
# 01: Standardized Data to Adjacency Matrix Parameters
# ========================================
LINGAM_RANDOM_STATE = None
# CPU acceleration of DirectLiNGAM (not LayeredLiNGAM). Use "reference" to
# reproduce the original lingam implementation; no GPU or external service.
LINGAM_BACKEND = os.environ.get("GCMAG_LINGAM_BACKEND", "fast")

# ========================================
# 02: Adjacency Matrix to Reachability Matrix Parameters
# ========================================
REACHABILITY_METHOD = "bootstrap"  # "deterministic" explicitly selects the old 0/1 summary
REACHABILITY_BOOTSTRAP_SAMPLES = 100
REACHABILITY_BOOTSTRAP_RANDOM_STATE = 0
REACHABILITY_MIN_EFFECT = 0.01
# Preserve frequencies for arbitrary bootstrap counts; rounding is opt-in.
REACHABILITY_ROUND_DIGITS = None

# User-facing examples in issue #39 use reachprob_1.csv for adjacency_matrix_0.csv.
REACHABILITY_OUTPUT_OFFSET = 1

# ========================================
# 03: CSV to Filtered Complex Parameters
# ========================================
# Weighted graph input for the core GCMag pipeline
# - Each CSV is a weighted adjacency matrix.
# - The causal wrapper writes DirectLiNGAM adjacency matrices to ADJACENCY_MATRIX_DIR
#   and then calls the same filtered-complex step with that directory.
GRAPH_INPUT_DIR = WEIGHTED_GRAPH_DIR
GRAPH_INPUT_PATTERN = "weighted_graph"
GRAPH_WEIGHT_TRANSFORM = "identity"

# Adjacency matrix file pattern used by the causal wrapper
# - Leave as empty string "" to read ALL CSV files in the directory
# - Specify a pattern (e.g., "adjacency_matrix") to read only files containing that text
# Example: "adjacency_matrix" will match "adjacency_matrix_0.csv", "adjacency_matrix_1.csv", etc.
ADJACENCY_MATRIX_PATTERN = "adjacency_matrix"
CAUSAL_GRAPH_WEIGHT_TRANSFORM = "neglogabs"

# Vertex subset selection
# - None: Use all vertices
# - List of integers: Use the induced graph on these vertices (e.g., [0, 1, 2, 3])
VERTEX_SUBSET = None  # Default: None (use all vertices)

# Maximum number of steps in a chain of pairwise-distinct vertices
# - None: Include all chains, at most N-1 steps for N selected vertices
# - Integer: Truncate chains to this many steps (may omit homology deaths)
# Steps use shortest distances, not necessarily input edges. Cycles are allowed
# unless negative; full chain enumeration can grow factorially on cyclic graphs.
MAX_PATH_LENGTH = None

# Weight processing parameters
WEIGHT_NOISE = 0  # Noise addition (typically 0)
WEIGHT_ROUNDING_DECIMALS = None  # Rounding decimals (None to disable)

# CSV reading debug display
CSV_PREVIEW_ROWS = 3  # Number of rows to display when previewing CSV
CSV_PREVIEW_COLS = 3  # Number of columns to display when previewing CSV

# CSV separator auto-detection
CSV_SEPARATORS = [',', ';', '\t', ' ']  # List of separators to try when auto-detecting CSV format

# Distance display precision (for debug/visualization)
DISTANCE_DISPLAY_DECIMALS_GRAPH = 3    # Decimal places for graph edge labels
DISTANCE_DISPLAY_DECIMALS_CONSOLE = 6  # Decimal places for console output

# Simplex tree generation tolerance (used in MagnitudeComplex)
# Controls numerical precision when comparing path lengths
SIMPLEX_TREE_TOLERANCE = (0.1**15) * 1.1

# ========================================
# 04: Persistence Diagram Parameters
# ========================================
# Coefficient field for iBMH: a prime 2 <= p <= 46337, or "Q" for exact rationals.
# A large prime does not certify the rational barcode.
# Changing the field can change barcodes; rerun step 04 and downstream results.
HOMOLOGY_COEFF_FIELD = "Q"

# "boundary" uses sparse exact reduction without GUDHI's inverse-table setup.
# "gudhi" is an optional DAG-only backend for prime fields; it can be faster
# on large complexes at small primes, but has costly initialization at 46337.
# Cyclic graphs always use boundary reduction. Q requires "boundary" on DAGs.
DAG_PERSISTENCE_BACKEND = "boundary"

# Maximum homology dimension to compute
# MAX_DIMENSION = 2

# Tolerance thresholds for persistence diagram calculation
PERSISTENCE_INTERVAL_TOLERANCE = 0.1**8   # Threshold for noise filtering (minimum interval length)
AUGMENTATION_TOLERANCE = 0.1**10          # Threshold for augmentation-based -1 homology

# ========================================
# 05: OT Distance Parameters
# ========================================
# Compare ALL bars in effect coordinates (exp(-birth), exp(-death)); +infinity maps to 0.
# False selects finite-only, length-coordinate OT when strong direct effects dominate.
# Masses remain unnormalized in either mode. See README for interpretation.
INFINITY_ALLOW = True

# Multiplier lambda of the squared source/target label costs; must be finite and positive.
OT_LABEL_LAMBDA = 1.0

# This script primarily uses default settings from POT library
OT_DISTANCE_OUTPUT_FILENAME = "latest_OT_distance.npy"
OT_DISTANCE_TIMESTAMP_PREFIX = "OT_distance"
OT_PAIRWISE_DISTANCES_FILENAME = "pairwise_OT_distances.csv"
OT_MATCHING_RANKINGS_FILENAME = "OT_real_match_rankings.csv"
OT_TOP_K_MATCHES = 15
OT_GAMMA_THRESHOLD = 0.0
OT_RANK_BY = "contrib"
OT_BIGM_FACTOR = 1000.0  # Kept for API compatibility; the compact formulation needs no big-M.
# Iteration cap of POT's network simplex. The library default (100000) is too
# small for diagrams with hundreds of points and silently returns a suboptimal
# plan; the run reports how many pairs hit the cap.
OT_NUM_ITERMAX = 10_000_000

# ========================================
# 06: Clustering Parameters
# ========================================
# MDS (Multidimensional Scaling) parameters
# MDS pre-reduces dimensions before UMAP to improve computational performance
# - Set to an integer (e.g., 5-100): Use MDS reduction to specified dimensions
# - Set to None: Skip MDS and apply UMAP directly to distance matrix
# Note: Changing this value significantly affects UMAP visualization results
MDS_N_COMPONENTS = 65  # Current: 65 dimensions (experimental, tested value)
MDS_RANDOM_STATE = 40  # Random seed for reproducibility

# UMAP (Uniform Manifold Approximation and Projection) parameters
UMAP_N_NEIGHBORS = 3   # Number of neighbors
# UMAP_N_COMPONENTS = 2  # Final dimensionality (for visualization)
# UMAP_MIN_DIST = 0.1    # Minimum distance
UMAP_RANDOM_STATE = 40 # Random seed for reproducibility

# DBSCAN (Density-Based Spatial Clustering) parameters
DBSCAN_EPS = 1.4       # Distance threshold for cluster formation
DBSCAN_MIN_SAMPLES = 3 # Minimum samples for a cluster

# Visualization parameters
PLOT_WIDTH = 800       # Plot width (pixels)
PLOT_HEIGHT = 800      # Plot height (pixels)

# Output filenames
CLUSTERING_JSON_FILENAME = "clustering.json"
CLUSTERING_HTML_FILENAME = "clustering.html"
CLUSTERING_POINTS_CSV_FILENAME = "clustering_points.csv"
CLUSTERING_LABELS_NPY_FILENAME = "clusters.npy"
CLUSTERING_MEDOIDS_JSON_FILENAME = "medoid_dict.json"
CLUSTERING_MEDOIDS_CSV_FILENAME = "medoids.csv"
CLUSTERING_SUMMARY_TXT_FILENAME = "clustering_summary.txt"

# ========================================
# 08: Persistence Diagram Plotting Parameters
# ========================================
DIAGRAM_FIGURE_SIZE = (10, 8)  # Figure size (inches)
DIAGRAM_DPI = 300              # Resolution
DIAGRAM_FORMAT = "pdf"         # Output format
DIAGRAM_PLOT_TYPE = "jpg"  # Plot type: "jpg" or "plotly"

# ========================================
# 09: Causal Graph Plotting Parameters
# ========================================
# Edge display parameters
CAUSAL_GRAPH_THRESHOLD = 0.0001  # Threshold for edge display
CAUSAL_GRAPH_BOLD = 6.0          # Edge thickness coefficient
CAUSAL_GRAPH_HEAD = 'normal'  # Arrow head style
CAUSAL_GRAPH_EDGE_LABEL_DECIMALS = 2  # Decimal places for edge weight labels

# Node color parameters
# Example: Blue for idx < 7 or idx == 10, red for others
BLUE_FILL_NODES = [0, 1, 2, 3, 4, 5, 6, 10]  # Node indices to fill with blue

# Graph layout
CAUSAL_GRAPH_LAYOUT = "dot"  # Graphviz layout engine (dot, neato, etc.)

# Output parameters
CAUSAL_GRAPH_FORMAT = "png"  # Output format
CAUSAL_GRAPH_DPI = 300       # Resolution

# ========================================
# Global Parameters
# ========================================
# RANDOM_STATE = 42  # Random seed for overall reproducibility (if used)
