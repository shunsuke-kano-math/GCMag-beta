# Graph Clustering via internal Blurred Magnitude Homology (GCMag)

[日本語版 README](README.ja.md)

GCMag is a graph clustering pipeline based on internal Blurred Magnitude Homology (iBMH). The core pipeline starts from weighted directed graphs and a vertex similarity matrix for each graph pair, computes persistence diagrams, compares them with OT distance, and clusters the input graphs. It computes iBMH for directed acyclic graphs (DAGs), and its Eulerian variant, with pairwise-distinct vertices in each chain, for graphs with cycles.

The repository also includes a causal-graph wrapper. The wrapper starts from tabular datasets, estimates weighted causal graphs with DirectLiNGAM, and then passes those graphs into the same weighted-graph iBMH pipeline.

**Public beta.** This release is available for testing and feedback. Interfaces and output formats may change.

## Demonstration

Explore the [six-template, 300-dataset causal DAG experiment](examples/causal_6clusters_300/README.md#english) to compare three vertex-label similarities in an offline interactive demo and a runnable notebook.

See the [demonstration with five causal regimes and 250 synthetic datasets](examples/causal_5clusters_250/README.md) for example graphs, clustering results, and a Jupyter notebook.

## Pipeline Overview

```mermaid
flowchart LR
    Graphs["weighted graph CSVs"]
    Similarity["graph-pair similarity matrices"]
    Simplex["filtered complexes"]
    PD["persistence diagrams"]
    OT["OT distance matrix"]
    Clustering["graph clusters"]
    Rankings["matching rankings"]

    Graphs --> Simplex
    Similarity --> OT
    Simplex --> PD
    PD --> OT
    OT --> Clustering
    OT --> Rankings
```

The causal wrapper adds a preprocessing layer:

```mermaid
flowchart LR
    Dataset["tabular datasets"]
    Std["standardized datasets"]
    Causal["DirectLiNGAM weighted causal graphs"]
    Reach["reachability matrices"]
    PairCorr["pairwise pooled correlations / manual similarities"]
    Core["GCMag weighted-graph core"]

    Dataset --> Std
    Std --> Causal
    Std --> PairCorr
    PairCorr --> Core
    Causal --> Reach
    Causal --> Core
    Reach --> Core
```

## Input Layout

### Weighted Graph Core

Use the core pipeline when you already have weighted graph adjacency matrices.

```text
first_input/
  weighted_graph/
    weighted_graph_0.csv
    weighted_graph_1.csv
    ...
  similarity_matrices/
    similarity_0_1.csv
    similarity_0_2.csv
    similarity_1_2.csv
    ...
  label.txt                 # optional; used for labeled similarity matrices
```

Each `weighted_graph_*.csv` should be a square weighted adjacency matrix. By default, an edge `i -> j` is read from row `i`, column `j`. Set `TRANSPOSE_ADJACENCY_MATRIX = True` in `config.py` if your files use the opposite convention.

Directed cycles and negative edge lengths are supported, provided there is no negative cycle after the weight transform. With `VERTEX_SUBSET`, validation and shortest distances use only the selected induced graph. Nonnegative self-loops are allowed but do not affect the result; a negative self-loop is a negative cycle. In input CSVs, zero, NaN, and infinity indicate no edge. A zero **length** produced by `neglogabs` (for an input weight of absolute value 1), or a zero shortest distance, is preserved.

The weighted graph core reads edge weights as-is by default. If your input weights are causal strengths or similarities that should be converted to lengths, pass `--weight-transform neglogabs` to apply `-log(abs(weight))`.

For pair-specific inputs (multiple CSVs, or a generated directory with a manifest), supply `similarity_<id1>_<id2>.csv` in `SIMILARITY_MATRIX_DIR` for each unordered graph-ID pair. For example, graphs `weighted_graph_2.csv` and `weighted_graph_7.csv` use `similarity_2_7.csv`; these are filename IDs, not row positions in the OT output. Its rows refer to vertices of graph 2 and its columns to vertices of graph 7. The reverse filename is also accepted and transposed; supplying both orientations is an error. The core requires every pair, including pairs with an empty PD. A lone user CSV is instead shared automatically across all pairs; the legacy `first_input/similarity_matrix.csv` is recognized when the directory has no CSVs.

Each file is a square matrix on the common vertex set, with finite entries in `[-1, 1]`. It can be headerless numeric CSV in graph vertex order, or a labeled CSV with row and column names matching `label.txt`; both axes are reordered to that file. Without `label.txt`, labeled rows and columns must already have the same order as the graph vertices. All matrices must have the same size. Signed similarities are accepted; OT uses their absolute values in the negative-log label cost, clipping to `[1e-12, 1]`.

The example preset supplies the same matrix for all three pairs: diagonal entries 1 and off-diagonal entries `0.6, 0.4, 0.5`. Edit each file independently to specify pair-dependent similarities.

#### One shared similarity matrix

To use one CSV for every graph pair, specify `--similarity-matrix`:

```bash
python main.py --similarity-matrix first_input/similarity_matrix.csv
python main_causal.py --similarity-matrix first_input/similarity_matrix.csv
```

Choose the first command for weighted graphs or the second for datasets. To recompute just OT and downstream results, add `--only 05 06 07`. For step 05 alone:

```bash
python 05_persistence_diagram_to_OT_distance.py --similarity-matrix first_input/similarity_matrix.csv
```

The shared file uses the same numeric/labeled CSV format as pair files. It is loaded once and used for all pairs; the causal wrapper skips pair input resolution and automatic correlations. `--similarity-matrix` and `--similarity-dir` cannot be combined in step 05. Without the shared option, pair inputs remain the default. A sample common matrix is provided at `examples/similarity_matrix.csv`.

### Causal Wrapper

Use the wrapper when your input is a collection of tabular datasets.

```text
first_input/
  dataset/
    dataset_0.csv
    dataset_1.csv
    ...
  similarity_matrices/
    similarity_0_1.csv
    similarity_0_2.csv
    similarity_1_2.csv
    ...
  label.txt                 # optional, but recommended for named variables
```

The wrapper standardizes each dataset, estimates a weighted causal adjacency matrix with DirectLiNGAM, computes reachability confidence matrices, and then runs the weighted-graph core.

If `first_input/similarity_matrices/` contains exactly one CSV, both runners and a direct step-05 invocation automatically use that matrix for **every graph pair**, regardless of its filename. No `--similarity-matrix` option, pair copies, or prepared datasets are needed for step 05. With no CSVs in that directory, the legacy `first_input/similarity_matrix.csv` is also recognized automatically; this preserves the input layout from before the pairwise-similarity change. A shared matrix is used as supplied, without graph-ID-dependent transposition. An explicit `--similarity-matrix CSV` takes precedence.

With multiple manual CSVs, the wrapper uses the pair files from `first_input/similarity_matrices/` where present. For each missing pair `(i,j)`, it vertically concatenates `std_dataset_i.csv` and `std_dataset_j.csv` from step 00 and computes the Pearson correlation matrix across numeric columns. Thus all similarity inputs may be omitted for a fully automatic causal run. The prepared datasets are the same ones used for graph inference, with the selected standardization setting. Numeric columns are selected and rows with missing numeric values are dropped as in step 01. A generated directory with `manifest.json` always retains its declared pair identities, even when it contains only one pair CSV; it is not reinterpreted as a shared user input.

Both datasets must have the same numeric column names and order; if `label.txt` is present, its order must agree too. Row counts may differ. Each retained row has equal weight, so larger datasets contribute more observations; the result includes between-dataset mean differences and is not an average of the two correlation matrices. A constant pooled column makes correlation undefined and requires a manual pair matrix.

Resolved manual matrices and generated correlations are saved separately in `intermediate/05_similarity_matrices/`, along with a provenance manifest. The wrapper passes this directory to the core. Rerunning `python main_causal.py --only 05` regenerates missing-manual pairs from the current prepared datasets, without treating earlier generated files as manual input. After changing similarities, rerun steps 05–07 (and any desired plots). For a direct core invocation, use `--similarity-dir path/to/pairs`. To use one common matrix for every pair, pass `--similarity-matrix CSV`; this skips pair inputs and correlation generation. The Python OT API still accepts an explicitly shared array, or a `gcmag_similarity.PairwiseSimilarities` provider.

For each dataset, step 02 draws 100 bootstrap samples by default (complete rows sampled with replacement, with the original sample size), fits a new DirectLiNGAM graph to every sample, removes edges with absolute effect below `REACHABILITY_MIN_EFFECT` (default `0.01`), and averages the resulting 0/1 reachability matrices. Thus `R[source, target]` is the fraction of fitted graphs containing a directed path from source to target, including indirect paths. The original-data graph from step 01 is used by the iBMH pipeline, and is not counted as a bootstrap replicate. The diagonal is 1 (reflexive reachability).

Step 02 needs the corresponding `std_dataset_*.csv` files from step 00 as well as the adjacency files. It matches their numeric IDs, fails if the data are missing, and never silently substitutes deterministic reachability. Each `reachprob_*.csv` has a `.metadata.json` sidecar recording the method, sample count, threshold, column names, and random seeds. Bootstrap frequencies are saved without decimal rounding by default. Their entries are passed to the existing OT confidence factors, which clip to `[1e-12, 1]`.

`REACHABILITY_BOOTSTRAP_SAMPLES` and `REACHABILITY_BOOTSTRAP_RANDOM_STATE` in `config.py` control the repeat count and seed (defaults: 100 and 0). Independent datasets run in parallel; per-dataset seeds depend on the numeric graph ID and remain stable when the worker count, file order, or selected subset changes. The bootstrap is the ordinary iid row bootstrap described in the manuscript; it does not preserve temporal dependence. A time-series resampling procedure would require a separate modeling choice.

To recompute confidence with explicit settings:

```bash
python 02_adjacency_matrix_to_reachability_matrix.py --method bootstrap --n-bootstraps 100 --random-state 0
```

For graph-only diagnostics, `--method deterministic` explicitly selects the old 0/1 reachability summary; this is not a bootstrap reliability estimate. After changing the confidence matrices, rerun step 05 and subsequent analysis steps to refresh OT distances and clustering. Existing outputs are not automatically updated.

The causal wrapper applies `-log(abs(weight))` to DirectLiNGAM edge weights before simplex-tree generation. This preserves the previous causal-graph behavior while keeping the weighted graph core raw by default.

Because this transform uses `abs(weight)`, it discards the sign of each causal-graph edge weight.

## Output Layout

```text
intermediate/
  00_std_dataset/           # causal wrapper only
  01_adjacency_matrix/      # causal wrapper output
  02_reachability_matrix/   # causal wrapper confidence output
  03_simplex_tree/
  04_persistence_diagram/
  05_similarity_matrices/  # causal wrapper: resolved pair similarities and manifest
  05_OT_distance/
  05_matching_rankings/
  06_clustering/
  07_cluster_profiles/
  08_diagram_plots/
  09_causal_graph/          # causal wrapper visualization
```

## Installation

Use Python 3.10-3.12.

```bash
python -m pip install -r requirements.txt
```

DirectLiNGAM requires the `lingam` package. OT distance calculation uses POT (`ot`).
`lingam` currently pins `scipy<=1.13.1`, which ships no wheels for Python 3.13, so on
3.13 pip tries to build scipy from source and fails without a Fortran compiler.

If pip needs to build PyGraphviz from source, follow the [PyGraphviz installation guide](https://pygraphviz.github.io/documentation/stable/install.html).

### Fast CPU DirectLiNGAM

The causal wrapper defaults to `LINGAM_BACKEND = "fast"` in `config.py`, using
Numba to accelerate symmetric pairwise independence scoring adapted from the
DirectLiNGAM implementation accompanying Suzuki's ECML-PKDD 2024 paper.
This is **DirectLiNGAM**, not LayeredLiNGAM. The original `lingam` fit loop,
residual updates, coefficient estimation, Adaptive Lasso pruning, and
`B[target, source]` convention are retained. Prior-knowledge searches,
nonfinite scores and near ties defer to the reference search. Attribution,
source hash and CC BY 4.0 terms are in
[`third_party/fast_direct_lingam/NOTICE.md`](third_party/fast_direct_lingam/NOTICE.md).

The first nontrivial fit compiles or loads the cached CPU kernel; repeated fits
and bootstrap samples reuse it. Startup can outweigh the gain for a single
small fit. Numba is included in `requirements.txt`; no CUDA GPU is required.
Floating-point reductions can differ, so validate graph and bootstrap results
on your inputs when switching backends. To select the original backend:

```bash
GCMAG_LINGAM_BACKEND=reference python main_causal.py
```

The Python API also accepts `estimate_adjacency_matrix(X, backend="reference")`.
Use `python benchmarks/benchmark_direct_lingam.py --samples 8000 --features 9`
to compare both backends on identical data. It reports first-fit time separately
from warm timings and checks causal order, signed coefficients and edge presence.

## Quick Start With Example Data

The repository includes a tiny weighted-graph example in `examples/`.

```bash
mkdir -p first_input
cp -R examples/weighted_graph first_input/
cp -R examples/similarity_matrices first_input/
cp examples/label.txt first_input/
python main.py --only 03 04 05
```

The three-graph example runs through persistence diagrams and the OT distance matrix. The default two-dimensional UMAP embedding in step 06 requires at least four graphs. For an example that runs through clustering, see the [synthetic causal-graph demo](examples/causal_5clusters_250/README.md).

The generated results are written to `intermediate/`, which is ignored by git.

## Usage

Run the weighted graph core:

```bash
python main.py
```

Skip persistence diagram plots:

```bash
python main.py --skip-plots
```

Run selected core steps:

```bash
python main.py --only 03 04
```

Run the causal-graph wrapper:

```bash
python main_causal.py
```

Run selected causal wrapper steps:

```bash
python main_causal.py --only 00 01 02
```

## Core Steps

### 03. Weighted Graph CSV to Filtered Complex

```bash
python 03_csv_to_simplex_tree.py
```

- Input: `first_input/weighted_graph/weighted_graph_*.csv`
- Output: `intermediate/03_simplex_tree/*.json`
- DAGs and cyclic graphs without negative cycles are supported.
- If `MAX_PATH_LENGTH = None`, all chains with pairwise-distinct vertices are included: at most `N-1` steps for `N` selected vertices. A smaller explicit limit truncates the chain complex and may omit finite bars whose deaths need longer chains. The number of chains can grow factorially on cyclic graphs.
- `manifest.json` records every input graph, including edgeless graphs, and the exact files generated for the current run. Old JSON files not listed in it are ignored. Failed runs produce a non-complete manifest and stop the pipeline.

A chain `(x0,...,xn)` has pairwise-distinct vertices and length `sum_i d(xi,xi+1)`, where `d` is shortest distance in the selected graph. Consecutive vertices need only be reachable, not joined by an input edge. Distinctness applies to the recorded vertices; shortest-distance segments need not be disjoint. The boundary deletes internal vertices and keeps both endpoints fixed. This Eulerian restriction agrees with ordinary iBMH on DAGs. For cyclic graphs, the order of internal vertices matters: `(u,v)` and `(v,u)` are different cells.

For a custom graph directory:

```bash
python 03_csv_to_simplex_tree.py --input-dir path/to/graphs --pattern graph
```

To convert edge weights with `-log(abs(weight))` before iBMH computation:

```bash
python 03_csv_to_simplex_tree.py --weight-transform neglogabs
```

Available weight transforms are:

- `identity`, `none`, or `raw`: read edge weights as-is.
- `neglogabs`: apply `-log(abs(weight))`, which is the default used by the causal wrapper.

### 04. Filtered Complex to Persistence Diagram

```bash
python 04_simplex_tree_to_persistence_diagram.py
```

- Input: `intermediate/03_simplex_tree/*.json`
- Output: `intermediate/04_persistence_diagram/latest_persistence_diagram.pkl`

DAGs and cyclic graphs both use sparse boundary-matrix reduction. Cyclic graphs keep the order of internal vertices; on DAGs the complex is the same as a simplex tree. The coefficient field is **the rational numbers $\mathbb{Q}$ by default**.

In the full complex, for each reachable distinct endpoint pair `(a,b)`, the empty cell is born at `delta=d(a,b)` and the first internal vertex is born at `eta=min_{x != a,b}(d(a,x)+d(x,b))`. The minimum is infinity when no such vertex exists. This gives the degree-1 interval `[delta,eta)`. Finite ordinary homology bars of the internal complex in degree `q` represent iBMH degree `q+2`; in degree zero these finite bars agree with reduced homology. The default OT includes finite and essential bars in effect coordinates, as described below. Zero-length intervals are excluded, also for the Eulerian variant; degree zero is zero.

`config.py` selects the coefficient field and, for DAGs, the backend:

```python
HOMOLOGY_COEFF_FIELD = "Q"            # exact rationals (default), or a prime from 2 to 46337
DAG_PERSISTENCE_BACKEND = "boundary"  # "gudhi" keeps the C++ simplex tree, for prime fields on DAGs only
```

Over `"Q"` the reduction cancels pivots with exact integer column operations and removes common factors, so no floating-point or large-prime approximation enters the homology coefficients; filtration values stay floats. Prime fields compute inverses on demand, avoiding GUDHI's inverse-table setup, which is slow at 46337. The GUDHI backend can be faster on large complexes at small primes; cyclic graphs always use boundary reduction. Results are cached per complex and field.

Changing the field can change the barcodes: a large prime does not certify the rational result. Use one field for all graphs of an analysis, and after changing it rerun **step 04 and everything downstream** (step-03 files can be reused). If step 04 is very slow over `"Q"`, `HOMOLOGY_COEFF_FIELD = 11`, optionally with the GUDHI backend on DAGs, is the cheaper fallback with the same caveat; it does not help with steps 03 or 05. [`benchmarks/benchmark_coefficient_fields.py`](benchmarks/benchmark_coefficient_fields.py) times the fields and backends on sample graphs.

The `pdss` entries remain `[interval, endpoint_pair, weight]`; the pickle also stores the parallel `ibmh_degrees`, `homology_coeff_field` (`"Q"` or the prime), finite-only metadata, and the input graph records in `graphs`. Empty graphs keep an empty diagram.

After upgrading, **regenerate steps 03 and 04**, then rerun downstream steps. The current format records the ordered cells needed for cyclic graphs, as well as the manifest and zero-distance relations. Missing augmentation data is an error, rather than silently assuming a birth of zero.

### 05. Persistence Diagram to OT Distance

```bash
python 05_persistence_diagram_to_OT_distance.py
```

- Input:
  - `intermediate/04_persistence_diagram/latest_persistence_diagram.pkl`
  - `first_input/similarity_matrices/similarity_<id1>_<id2>.csv`
  - optionally `intermediate/02_reachability_matrix/reachprob_*.csv`
- Output:
  - `intermediate/05_OT_distance/latest_OT_distance.npy`
  - `intermediate/05_OT_distance/pairwise_OT_distances.csv`
  - `intermediate/05_matching_rankings/OT_real_match_rankings.csv`

If reachability matrices are not present, all persistence points use confidence `1.0`.

Each point has unnormalized mass `q * (exp(-birth) + exp(-death))`; the masses are not divided by their sum. The OT objective is also no longer divided by two before taking its square root. Empty-diagram comparisons retain the existing all-deletion calculation, now using these unnormalized masses.

Confidence multiplies both the point mass and the squared deletion unit cost, which defaults to `q * max((exp(-birth)-exp(-death))^2 / 2, floor_sq)`. Thus deletion expenses include two factors of `q`. Confidence clipping, the negative-log similarity label cost, the adaptive floor (including the empty-side fallback of 1), and the compact partial-transport solver are unchanged.

Rerun **step 05 and downstream ranking, clustering, and profile computations** after this change. Rankings now contain unnormalized transported masses, and `contrib_sq` contributes directly to the reported OT score squared. Existing scores cannot be compared directly with the new scores.

Reachability files are selected using each input's original numeric filename ID and `REACHABILITY_OUTPUT_OFFSET`. OT matrix rows, ranking indices, and clustering indices remain positions in the input list; `intermediate/05_OT_distance/graph_index.json` maps those positions to original graph IDs and filenames.

#### Infinite bars and effect-coordinate costs

The default is `INFINITY_ALLOW = True` in `config.py`: finite and infinite bars are compared in **effect coordinates**. Run step 04 to populate the full-barcode cache, then step 05:

```bash
python 04_simplex_tree_to_persistence_diagram.py
python 05_persistence_diagram_to_OT_distance.py
```

If strong direct causal relations dominate the comparison and obscure differences in detours or higher-degree structure, finite-only length-coordinate comparison may behave better for the task:

```bash
python 05_persistence_diagram_to_OT_distance.py --infinity-allow=false
```

This fallback omits infinite bars and uses the original birth/death coordinates for finite bars. It is a sensitivity check, not a guarantee of better clustering. Set `INFINITY_ALLOW = False` in `config.py` to use it in pipeline runners. The Python pairwise and matrix APIs follow the configured default for raw diagrams and accept `infinity_allow=False` explicitly. In the pairwise API, already prepared `DiagramArrays` retain their selected mode when no override is supplied. Both `--infinity-allow` and `--infinity_allow` spellings are accepted.

**Effect-coordinate mode applies to finite bars as well as infinite bars.** All intervals `[s,t)` use coordinates `(exp(-s), exp(-t))`, with `exp(-infinity)=0`. In the squared point-to-point cost, replace `(s-s')^2+(t-t')^2` by `(exp(-s)-exp(-s'))^2+(exp(-t)-exp(-t'))^2`. The label cost is unchanged. The squared deletion unit cost becomes `q * max((exp(-s)-exp(-t))^2 / 2, floor_sq)`. The floor uses the same nearest-neighbor/median rule, evaluated with the new costs, and is still 1 against an empty diagram. Mass stays `q * (exp(-s)+exp(-t))`, without normalization; deletion expenses still contain `q^2`.

Finite and infinite bars can be matched to each other. In particular `(s,T)` converges in coordinate cost and mass to `(s,infinity)` as `T` increases. Infinite bars have finite deletion costs; no arbitrary maximum death time is introduced.

Interpretation and limitations:

- For causal inputs transformed with `neglogabs`, the coordinates measure effect magnitudes. Costs emphasize **absolute effect differences**, whereas length-coordinate costs emphasize ratios. Together with the mass weighting, this can make shared strong causal relations dominate clustering. For generic `identity`-weighted graphs this causal interpretation does not follow: the option instead chooses an exponential comparison scale.
- Infinite degree-1 bars of an untruncated DAG record cover relations of its reachability order. Including them can separate chain-like graphs whose finite diagrams are empty, but can also reduce the relative influence of finite-bar features. Higher-degree essential bars are included as well; degrees are still pooled.
- Weak effects lie near the origin. Near-diagonal points can also represent two strong, nearly equal effects, so proximity to the diagonal does **not** by itself mean weak causality. Keeping the positive deletion floor does not resolve instability when a bar disappears on the diagonal. This option is not a general graph-level stability guarantee.
- The unchanged label cost now has a different scale relative to the coordinate cost. Negative lengths give effects above 1 and can amplify cost and mass. Do not compare scores or reuse clustering thresholds across modes without checking them. Use the same mode for all graphs in one analysis.
- Infinite bars from a `MAX_PATH_LENGTH`-truncated complex can be artifacts of omitted filling chains. Keep it `None` when interpreting bars as essential features of the full complex. Including more bars also increases OT memory and run time.

Step 04 now saves `pdss_all` and `ibmh_degrees_all` alongside the unchanged finite-only `pdss` and `ibmh_degrees`. It removes one earliest essential ordinary H_0 bar per nonempty internal complex to compute **reduced** homology; an empty internal complex contributes its degree-1 infinite bar. Zero-length bars remain excluded. A cache missing `pdss_all` raises an instruction to rerun step 04 under the default mode; it remains readable with `infinity_allow=False`. This addition does not require rebuilding step 03 if its manifest is current.

After switching modes, rerun step 05 and downstream clustering/profiles. The existing output paths are reused, so save results separately when comparing modes. `latest_OT_distance.json` and timestamped JSON companions record the selected mode. Matching CSV birth/death columns retain the **original length coordinates** (`inf` for infinite death); `cost` and `contrib_sq` use the selected mode. Step 08 continues to plot the legacy finite-only diagrams in length coordinates.

### 06. OT Distance to Clustering

```bash
python 06_OT_distance_to_clustering.py
```

- Input:
  - `intermediate/05_OT_distance/latest_OT_distance.npy`
- Output:
  - `intermediate/06_clustering/clustering.json`
  - `intermediate/06_clustering/clustering.html`
  - `intermediate/06_clustering/clustering_points.csv`
  - `intermediate/06_clustering/clusters.npy`
  - `intermediate/06_clustering/medoid_dict.json`
  - `intermediate/06_clustering/medoids.csv`

### 07. Cluster Profiles

```bash
python 07_cluster_profiles.py
```

- Input:
  - `intermediate/06_clustering/clusters.npy`
  - `intermediate/06_clustering/medoid_dict.json`
  - `intermediate/05_matching_rankings/OT_real_match_rankings.csv`
- Output:
  - `intermediate/07_cluster_profiles/cluster_XX_match_freq_OT.csv`

#### Explain clusters with shared scores

Run `python main.py --skip-plots --shared-scores` to save real matches above mass 10⁻¹² from every graph pair and rank endpoint correspondences. A match with mass γ and squared unit cost c, including the label term, receives the score `2γ/(Mᵢ+Mⱼ) × exp(−c/τ)`, where Mᵢ and Mⱼ are the total diagram masses.

**τ (`--tau`)** is a positive cost scale. Smaller values favor low-cost matches. Larger values move the ranking toward transported mass fraction. At c = τ, the discount is about 0.37. The default is the mass-fraction-weighted median of positive c. If all costs are zero or there are no real matches, the default is 1.

```bash
python main.py --skip-plots --shared-scores --tau 0.25
python 07_cluster_profiles.py --shared-scores --tau 0.5
```

The second command reuses `intermediate/05_matching_rankings/shared_matches.csv` from step 05 and the cluster assignments from step 06. τ affects the explanation scores and ranks. The within- and between-cluster means, excesses over other categories, and both ranks are saved in `intermediate/07_cluster_profiles/shared_rankings.csv`.

### 08. Persistence Diagram Plotting

```bash
python 08_persistence_diagram_plotting.py
```

- Input: `intermediate/04_persistence_diagram/latest_persistence_diagram.pkl`
- Output: `intermediate/08_diagram_plots/persistence_diagram_*.jpg` or `.html`

## Causal Wrapper Steps

The causal wrapper runs these additional preprocessing and visualization steps around the core:

- `00_data_to_stddata.py`: `dataset_*.csv` to `std_dataset_*.csv`
- `01_stddata_to_adjacency_matrix.py`: standardized data to DirectLiNGAM weighted adjacency matrices
- `02_adjacency_matrix_to_reachability_matrix.py`: adjacency matrices to reachability confidence matrices
- `09_causal_graph_plotting.py`: causal graph visualization

The wrapper calls `03_csv_to_simplex_tree.py` with `intermediate/01_adjacency_matrix` as its graph input directory, then runs the shared core steps from `04` through `08`.

It explicitly passes `--transpose-adjacency-matrix` because LiNGAM matrices use row=target, column=source. This keeps iBMH endpoint labels consistent with step 02's reachability matrices without changing the weighted graph core's input convention.

## Configuration

Edit `config.py` to change paths, graph conventions, standardization mode, DirectLiNGAM settings, the chain-length limit (`MAX_PATH_LENGTH`), OT ranking options, clustering parameters, and plotting options.

Important settings:

- `GRAPH_INPUT_DIR`: weighted graph core input directory.
- `GRAPH_INPUT_PATTERN`: filename pattern for weighted graph CSVs.
- `GRAPH_WEIGHT_TRANSFORM`: default weight transform for the weighted graph core (`identity` by default).
- `CAUSAL_GRAPH_WEIGHT_TRANSFORM`: weight transform used by the causal wrapper (`neglogabs` by default).
- `SIMILARITY_MATRIX_DIR`: manual graph-pair similarity CSVs.
- `SIMILARITY_MATRIX_PATH`: legacy shared CSV, used automatically when the input directory has no CSVs.
- `CAUSAL_SIMILARITY_DIR`: resolved pair similarities generated by the causal wrapper.
- `LINGAM_BACKEND`: `"fast"` (default, CPU/Numba) or `"reference"`; override with `GCMAG_LINGAM_BACKEND`.
- `MAX_PATH_LENGTH`: maximum number of steps in a chain, not its metric length; leave `None` for the full Eulerian complex (which agrees with the ordinary internal complex on DAGs).
- `INFINITY_ALLOW`: `True` by default; includes infinite bars and uses effect-coordinate costs for all bars. Use `False` for finite-only length-coordinate comparison if strong direct effects dominate (see step 05).
- `HOMOLOGY_COEFF_FIELD`: `"Q"` (default) or a supported prime such as 46337.
- `DAG_PERSISTENCE_BACKEND`: `"boundary"` (default) or `"gudhi"` for prime coefficients on DAGs.
- `MDS_N_COMPONENTS`, `UMAP_N_NEIGHBORS`, `DBSCAN_EPS`, `DBSCAN_MIN_SAMPLES`: clustering controls.
- `N_JOBS`: worker processes for steps 01, 03, 04, and 05 (`-1` uses all cores, `1` runs sequentially; the environment variable `GCMAG_N_JOBS` overrides it).
- `OT_NUM_ITERMAX`: iteration cap of the exact OT solver. The run warns when a pair reaches it, since its distance is then only an upper bound.

## Performance

The pipeline is dominated by step 05 once persistence diagrams have hundreds of points: the OT distance is computed for every pair of graphs, and each pair costs roughly the square of the diagram size. The implementation keeps the computed values unchanged while removing the overhead:

- Step 05 builds the ground-cost matrix with numpy broadcasts instead of a Python loop over all point pairs, and solves the transport problem in the compact `(n1+1) x (n2+1)` form, where each diagram's diagonal is one extra node, instead of the `(n1+n2) x (n1+n2)` big-M form. Both have the same optimum; the compact one has about a quarter of the variables.
- Step 03 enumerates the chains of all endpoint pairs with one depth-first search per source vertex, and computes shortest distances with one single-source search per vertex. The pair JSON files are unchanged, including the order of words.
- Step 04 uses sparse boundary reduction with clearing on both graph types. The filtered complex is built from the pair file with array operations (face closure, filtration checks, and rounding corrections for all words at once; a plain dictionary pass for files with few words), so reading a file is no longer the dominant cost for large graphs. The optional GUDHI DAG backend retains batch insertion.
- Steps 01, 03, 04, and 05 process datasets, graphs, and rows of the OT distance matrix in parallel worker processes (`N_JOBS`). Step 04's unit of work is a run of endpoint-pair files of about equal total size (a large file is a task of its own), and step 03 splits a graph's source vertices among the workers when there are fewer graphs than workers, so a handful of large graphs still uses every core. Each worker holds one pair's cost matrix at a time, so memory stays small for diagrams with hundreds of points. Starting the worker pool takes about a second, which is only noticeable on tiny inputs; set `N_JOBS = 1` for those.
- With a single worker, `run_persistent_homology_analysis` returns the filtered complexes as before; with several, the `trees` entries are `[None, pair]` because the complexes live in the worker processes.

`MAX_PATH_LENGTH` is not a free speedup: truncating chains omits finite bars (on cyclic graphs most finite bars live in the top degrees), so leave it `None` unless the truncated invariant is what you want.

`benchmarks/run_benchmark.py` times steps 03-05 on random graphs and can compare two checkouts on the same inputs, including a check that both produce identical diagrams and OT distances:

```bash
python benchmarks/run_benchmark.py --n-vars 14 --n-graphs 60 --baseline-root ../gcmag-baseline
```

On an Apple M4 Pro (14 cores, 64 GB, Python 3.12) the current code against the earlier implementation gives 52.6 s → 2.7 s for 60 graphs on 14 vertices and 111 s → 3.0 s for 40 graphs on 16 vertices (density 0.6), with identical persistence diagrams and OT distances agreeing to 1e-9. Most of the gain is single-core (with `--n-jobs 1`: 2.9 s and 7.4 s); the worker pool adds another 2-3x on the larger diagrams.

## Repository Notes

Generated outputs in `intermediate/` and private input data in `first_input/` are intended to stay local unless you intentionally add example data for publication.

## License

An open-source license for GCMag has yet to be selected. See the [Fast DirectLiNGAM notice](third_party/fast_direct_lingam/NOTICE.md) for attribution and licensing of the adapted scoring code.

## Regression Tests

```bash
python -m unittest discover -s tests -v
```

The tests include explicit low-degree counterexamples and an independent reduction of the internal boundary matrix over the coefficient field for small positive and signed graphs. They also check cyclic graphs, vertex order, zero-length edges, empty-graph identity, stale output files, causal orientation, and rejection of negative cycles.


### Label-cost weight λ

Set `OT_LABEL_LAMBDA` in `config.py` (default `1.0`) to the positive multiplier λ of the squared source/target label costs. Override it for step 05 with:

```bash
python 05_persistence_diagram_to_OT_distance.py --label-lambda 2.0
```

The squared ground cost is `squared coordinate differences + λ × squared label costs`. This applies to both finite-only and exponentiated diagrams. The deletion floor is computed from these combined costs, so changing λ can change the floor as well. Use a finite positive value and the same value for all pairs in an analysis. The output JSON records λ. Rerun step 05 and downstream clustering/profiles after changing it.

## Credits

- **Shunsuke Kano** wrote the original code underlying GCMag.
- **Takeru Asaka** contributed to preparing the code for public release and drafting the initial README.
- **Shunsuke Tada** created the demonstration.

Subsequent revisions to the code and documentation have been made with assistance from OpenAI Codex.
