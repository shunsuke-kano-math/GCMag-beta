# Graph Clustering via internal Blurred Magnitude Homology (GCMag) — 日本語版

[English README](README.md)

GCMag は internal Blurred Magnitude Homology（iBMH）に基づくグラフクラスタリングのパイプラインです。基本の処理では、重み付き有向グラフの集合とグラフ対ごとの頂点間 similarity matrix を入力として、persistence diagram を計算し、OT distance で比較して、入力グラフをクラスタリングします。有向非巡回グラフ（DAG）では iBMH、閉路のあるグラフでは各鎖の頂点がすべて異なる Eulerian 版の iBMH を計算します。

このリポジトリには、因果グラフ向けのラッパーも含まれています。表形式のデータセットから DirectLiNGAM で重み付き因果グラフを推定し、そのグラフを同じ iBMH パイプラインに渡します。

**公開ベータ版。** 動作確認とフィードバックを目的とした先行版です。コマンドや出力形式は今後変わる場合があります。

## デモンストレーション

[6種類の因果構造・300データセットのデモ](examples/causal_6clusters_300/README.md#日本語)では、3通りの頂点ラベル類似度でクラスタリング結果がどう変わるかを、オフラインの対話型HTMLとノートブックで確認できます。

[5種類の因果構造・250個の合成データセットを使うデモ](examples/causal_5clusters_250/README.ja.md)で、グラフの例・クラスタリング結果・Jupyter ノートブックを確認できます。

## パイプラインの概要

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

causal-graph wrapper では、前処理が加わります。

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

## 入力ファイルの配置

### weighted-graph core

重み付きグラフの隣接行列が既にある場合は、基本処理を使います。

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
  label.txt                 # 任意。行・列にラベルが付いた similarity matrix に使用
```

各 `weighted_graph_*.csv` は、正方形の重み付き隣接行列としてください。デフォルトでは、行 `i`、列 `j` の値を辺 `i -> j` の重みとして読み込みます。ファイルが逆の規約を使っている場合は、`config.py` で `TRANSPOSE_ADJACENCY_MATRIX = True` を設定してください。

重みの変換後に負閉路がなければ、有向閉路や負の長さの辺を含むグラフも計算できます。`VERTEX_SUBSET` を指定した場合、検証と最短距離の計算は選択した頂点の誘導部分グラフ内で行います。非負の長さの自己ループは許容しますが、結果には影響しません。負の自己ループは負閉路としてエラーにします。入力 CSV のゼロ、NaN、無限大は辺の不在を表します。一方、絶対値 1 の重みを `neglogabs` で変換して得た**長さゼロの辺**や、ゼロとなる最短距離は保持します。

基本処理では、デフォルトで辺の重みをそのまま読み込みます。入力の重みが因果効果の強さや類似度であり、長さに変換したい場合は、`--weight-transform neglogabs` を指定して `-log(abs(weight))` を適用してください。

ペア別入力（複数CSV、またはmanifest付き生成済みフォルダ）では、入力グラフの各非順序対について、`SIMILARITY_MATRIX_DIR` に `similarity_<id1>_<id2>.csv` を置きます。例えば `weighted_graph_2.csv` と `weighted_graph_7.csv` には `similarity_2_7.csv` を使います。番号は OT 出力の行番号ではなく、入力ファイル名のグラフ ID です。行はグラフ2、列はグラフ7の頂点に対応します。逆順のファイル名も転置して読み込めますが、両方の向きを置くとエラーになります。core では、PD が空のグラフを含め、すべての対の入力が必要です。手入力CSVが1つだけなら全対に共通で使い、フォルダ内にCSVがなければ旧形式の `first_input/similarity_matrix.csv` を自動認識します。

各ファイルは共通の頂点集合上の正方行列で、成分は `[-1, 1]` の有限値とします。グラフの頂点順に並べたヘッダーなし数値 CSV、または `label.txt` と行名・列名が一致するラベル付き CSV を使えます。後者は両軸を `label.txt` の順に並べ直します。`label.txt` がない場合、行・列ともにグラフの頂点順である必要があります。行列のサイズは全対で揃えてください。符号付きの類似度も入力できます。OT のラベルコストでは絶対値を `[1e-12, 1]` に切り詰めて負の対数を取ります。

サンプルのプリセットは3対とも同じ行列で、対角成分は1、非対角成分は `0.6, 0.4, 0.5` です。各ファイルを個別に編集すると、グラフ対ごとに類似度を指定できます。

#### 一つの共通行列を全対に使う場合

`--similarity-matrix` で共通 CSV を指定します。

```bash
python main.py --similarity-matrix first_input/similarity_matrix.csv
python main_causal.py --similarity-matrix first_input/similarity_matrix.csv
```

重み付きグラフから実行する場合は上、データセットから実行する場合は下のコマンドを使います。OT と後段のみ再計算する場合は `--only 05 06 07` を追加してください。ステップ 05 だけを直接実行する場合は、次のコマンドです。

```bash
python 05_persistence_diagram_to_OT_distance.py --similarity-matrix first_input/similarity_matrix.csv
```

共通 CSV の数値・ラベル付き形式は対ごとのファイルと同じです。一度読み込んだ行列を全対に使い、causal wrapper でも対ごとの入力処理と相関の自動生成を省略します。ステップ 05 では `--similarity-dir` と同時指定できません。このオプションを省略すると、対ごとの入力方式になります。共通行列のサンプルは `examples/similarity_matrix.csv` にあります。

### causal-graph wrapper

表形式のデータセットの集合を入力する場合は、このラッパーを使います。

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
  label.txt                 # 任意。変数名を扱う場合は推奨
```

ラッパーは各データセットを標準化し、DirectLiNGAM で weighted causal adjacency matrix を推定して、reachability confidence matrix を計算した後、weighted-graph core を実行します。

`first_input/similarity_matrices/` 内のCSVが1つだけなら、ファイル名にかかわらず、その行列を**全グラフ対に共通で使います**。両runnerとステップ05の直接実行で自動認識し、`--similarity-matrix` の指定、ペアごとのコピー、相関生成用データは不要です。同フォルダにCSVがなければ、以前の `first_input/similarity_matrix.csv` も自動認識するため、ペア別入力対応前の入力構成で実行できます。共通行列はグラフIDによって転置せず、そのまま使います。明示した `--similarity-matrix CSV` が最優先です。

手入力CSVが複数ある場合、ステップ 05 の前に `first_input/similarity_matrices/` に手入力がある対はそれを使用します。不足する対 `(i,j)` は、ステップ 00 の `std_dataset_i.csv` と `std_dataset_j.csv` を縦に結合し、数値列間の Pearson 相関行列を計算します。すべて自動生成する場合、similarity の入力は不要です。相関にはグラフ推定と同じ前処理済みデータを使うので、選択した標準化の設定が反映されます。ステップ 01 と同様、数値列を選び、数値列に欠損を含む行を除きます。`manifest.json` がある生成済みフォルダは、CSVが1つでも記録済みのペア対応を維持し、共通入力には読み替えません。

二つのデータセットの数値列名と順序は一致させてください。`label.txt` がある場合、その順序も一致させます。行数は異なっていても構いません。残った各行を等しく扱うため、行数が多いデータセットの寄与が大きくなります。データセット間の平均差も相関に影響し、二つの相関行列の平均とは異なります。結合後も定数となる列がある場合、相関が定義できないため、その対の行列を手入力してください。

解決した手入力行列と生成した相関行列は、出所を記録する manifest とともに `intermediate/05_similarity_matrices/` に保存し、このディレクトリを core に渡します。`python main_causal.py --only 05` で再実行すると、手入力のない対を現在の前処理済みデータから再生成します。以前生成した行列を手入力として流用することはありません。類似度を変更したらステップ 05–07 と必要な図を再実行してください。core の直接実行では `--similarity-dir path/to/pairs` で入力先を指定できます。一つの行列を全対で使う場合は `--similarity-matrix CSV` を指定してください。この場合、対ごとの入力と相関の自動生成を省略します。Python の OT API は、明示的に渡す共通配列と `gcmag_similarity.PairwiseSimilarities` の両方に対応します。

ステップ 02 は、各データセットから元と同じ行数の標本を復元抽出し、各標本に DirectLiNGAM を当て直します。これを既定で 100 回繰り返し、各グラフで絶対値が `REACHABILITY_MIN_EFFECT`（既定値 `0.01`）未満の辺を除いてから、0/1 の到達可能性行列を平均します。`R[始点, 終点]` は、間接経路も含めて、その方向に到達できた標本の割合です。対角成分は自分自身への到達可能性として 1 とします。iBMH に渡すグラフは引き続きステップ 01 の元データによる推定であり、これはブートストラップの反復回数には含めません。

そのためステップ 02 には、隣接行列だけでなくステップ 00 の対応する `std_dataset_*.csv` が必要です。数値 ID で対応付け、元データがなければエラーにします。決定的な 0/1 行列への自動フォールバックは行いません。各 `reachprob_*.csv` に `.metadata.json` を添え、方法・反復回数・閾値・列名・乱数シードを記録します。既定では頻度を小数点以下で丸めずに保存し、後段の既存の OT 処理で `[1e-12, 1]` に切り詰めて使います。

反復回数は `config.py` の `REACHABILITY_BOOTSTRAP_SAMPLES`、シードは `REACHABILITY_BOOTSTRAP_RANDOM_STATE` で設定します（既定値は 100、0）。並列化は独立したデータセット単位で行います。各データセットのシードはグラフの数値 ID から決めるので、ワーカー数・処理順・処理するデータセットの部分集合を変えても変わりません。ここでの復元抽出は原稿に記載された通常の行単位ブートストラップで、時間依存を保存するものではありません。時系列用の再標本化は別途選択が必要です。

設定を明示して信頼度を再計算する例:

```bash
python 02_adjacency_matrix_to_reachability_matrix.py --method bootstrap --n-bootstraps 100 --random-state 0
```

グラフだけの診断には `--method deterministic` で従来の 0/1 到達可能性を明示的に選べますが、これはブートストラップによる信頼度ではありません。信頼度を変更した後は、ステップ 05 以降も再実行して OT 距離とクラスタリングを更新してください。既存の計算結果は自動更新しません。

causal-graph wrapper では、simplex tree を生成する前に DirectLiNGAM の辺の重みに `-log(abs(weight))` を適用します。これにより、因果グラフに対する従来の動作を保ちつつ、weighted-graph core ではデフォルトで元の重みを使用します。

この変換は `abs(weight)` を使うため、因果グラフの各辺の重みの符号は失われます。

## 出力ファイルの配置

```text
intermediate/
  00_std_dataset/           # causal-graph wrapper でのみ使用
  01_adjacency_matrix/      # causal-graph wrapper の出力
  02_reachability_matrix/   # causal-graph wrapper が出力する信頼度
  03_simplex_tree/
  04_persistence_diagram/
  05_similarity_matrices/  # causal wrapper: resolved pair similarities and manifest
  05_OT_distance/
  05_matching_rankings/
  06_clustering/
  07_cluster_profiles/
  08_diagram_plots/
  09_causal_graph/          # causal-graph wrapper による可視化
```

## インストール

Python 3.10〜3.12 を使ってください。

```bash
python -m pip install -r requirements.txt
```

DirectLiNGAM には `lingam` パッケージが必要です。OT distance の計算には POT（`ot`）を使います。

### 高速CPU版DirectLiNGAM

因果ラッパーの既定は `config.py` の `LINGAM_BACKEND = "fast"` です。
SuzukiのECML-PKDD 2024論文に付属するDirectLiNGAM実装を参考に、
対称な変数ペアの独立性スコア計算をNumbaで高速化しています。
LayeredLiNGAMへの手法変更ではありません。`lingam` のfitループ、残差更新、
係数推定、Adaptive Lassoによる枝刈り、`B[終点, 始点]` の向きを維持します。
事前知識を使う探索、非有限スコア、数値的に僅差の候補は従来の探索で処理します。
出典・ソースのハッシュ・CC BY 4.0の利用条件は
[`third_party/fast_direct_lingam/NOTICE.md`](third_party/fast_direct_lingam/NOTICE.md)
に記録しています。

初回の非自明なfitではCPUカーネルのコンパイルまたはキャッシュ読込が発生し、
以降のfitやBootstrapで再利用します。小さいデータを一度だけ推定する場合は、
起動時間が高速化の利点を上回ることがあります。Numbaはrequirementsに含めており、
CUDA GPUは不要です。浮動小数点の集計順序は異なり得るため、切替時には使用する
データでグラフとBootstrap結果を確認してください。従来版を選ぶ場合は次を使います。

```bash
GCMAG_LINGAM_BACKEND=reference python main_causal.py
```

Python APIでは `estimate_adjacency_matrix(X, backend="reference")` も指定できます。
`python benchmarks/benchmark_direct_lingam.py --samples 8000 --features 9`
で同じデータに対する両版の時間、因果順序、符号付き係数、辺の有無を比較できます。
初回fitの時間は定常時の時間と分けて表示します。
`lingam` は現在 `scipy<=1.13.1` を要求しており、この scipy には Python 3.13 用の wheel が
ないため、3.13 では pip が scipy のソースビルドを試みて（Fortran コンパイラがなければ）失敗します。

PyGraphviz をソースからビルドする場合は、[PyGraphviz のインストールガイド](https://pygraphviz.github.io/documentation/stable/install.html)を参照してください。

## サンプルデータによるクイックスタート

小さな重み付きグラフのサンプルが `examples/` にあります。

```bash
mkdir -p first_input
cp -R examples/weighted_graph first_input/
cp -R examples/similarity_matrices first_input/
cp examples/label.txt first_input/
python main.py --only 03 04 05
```

3グラフのサンプルでは、パーシステンス図とOT距離行列を計算します。ステップ06の既定の2次元UMAP埋め込みには、4グラフ以上が必要です。クラスタリングまで実行する例は[合成データを使った因果グラフのデモ](examples/causal_5clusters_250/README.ja.md)を参照してください。

生成された結果は `intermediate/` に書き込まれます。このディレクトリは Git の追跡対象から除外されています。

## 使い方

weighted-graph core を実行します。

```bash
python main.py
```

persistence diagram の描画を省略します。

```bash
python main.py --skip-plots
```

基本処理の特定のステップだけを実行します。

```bash
python main.py --only 03 04
```

causal-graph wrapper を実行します。

```bash
python main_causal.py
```

causal-graph wrapper の特定のステップだけを実行します。

```bash
python main_causal.py --only 00 01 02
```

## 基本処理の各ステップ

### 03. 重み付きグラフの CSV からフィルター付き複体へ

```bash
python 03_csv_to_simplex_tree.py
```

- 入力: `first_input/weighted_graph/weighted_graph_*.csv`
- 出力: `intermediate/03_simplex_tree/*.json`
- DAG に加え、負閉路のない有向グラフを計算できます。
- `MAX_PATH_LENGTH = None` の場合、頂点がすべて異なる鎖をすべて含めます。選択した頂点数を `N` とすると、最大 `N-1` ステップです。小さい上限を指定すると鎖複体が切り詰められ、消滅に長い鎖を必要とする有限区間を取りこぼす場合があります。閉路のあるグラフでは、鎖の数が最悪の場合に階乗のオーダーで増えます。
- `manifest.json` に、辺のないグラフを含むすべての入力と、今回生成したファイルの一覧を記録します。一覧にない過去の JSON は読み込みません。処理が失敗した場合はマニフェストを未完了として記録し、パイプラインを停止します。

鎖 `(x0,...,xn)` の頂点はすべて異なり、その長さは選択したグラフの最短距離 `d` を用いた `sum_i d(xi,xi+1)` です。連続する頂点間には到達可能性があればよく、入力の辺で直接つながっている必要はありません。頂点の重複を禁止するのは鎖に記録した頂点についてであり、各区間の最短経路が交わることは許します。境界は内部頂点を削除し、両端点を保ちます。この Eulerian 制限は DAG では通常の iBMH と一致します。閉路のある場合には内部頂点の順序が重要で、`(u,v)` と `(v,u)` は異なるセルです。

グラフが別のディレクトリにある場合:

```bash
python 03_csv_to_simplex_tree.py --input-dir path/to/graphs --pattern graph
```

iBMH の計算前に、辺の重みを `-log(abs(weight))` で変換する場合:

```bash
python 03_csv_to_simplex_tree.py --weight-transform neglogabs
```

使用できる重みの変換方法は次のとおりです。

- `identity`、`none`、`raw`: 辺の重みをそのまま使用します。
- `neglogabs`: `-log(abs(weight))` を適用します。causal-graph wrapper ではこれがデフォルトです。

### 04. フィルター付き複体から persistence diagram へ

```bash
python 04_simplex_tree_to_persistence_diagram.py
```

- 入力: `intermediate/03_simplex_tree/*.json`
- 出力: `intermediate/04_persistence_diagram/latest_persistence_diagram.pkl`

DAG・閉路のあるグラフとも疎な境界行列の簡約で計算します。閉路のあるグラフでは内部頂点の順序を保持し、DAG では simplex tree と同じ複体になります。**係数体の既定値は有理数体 $\mathbb{Q}$ です。**

鎖を切り詰めない場合、到達可能な異なる端点の組 `(a,b)` ごとに、空セルの出現時刻を `delta=d(a,b)`、最初の内部頂点の出現時刻を `eta=min_{x != a,b}(d(a,x)+d(x,b))` とします。そのような頂点がない場合、最小値は無限大です。これにより 1 次の区間 `[delta,eta)` が得られます。内部複体の通常のホモロジーの `q` 次の有限区間は、iBMH の `q+2` 次に対応します。有限区間については、0 次の通常のホモロジーと被約ホモロジーの区間は一致します。既定の OT は、有限区間と無限区間の両方を効果座標で比較します。Eulerian 版でも長さゼロの区間は除外します。0 次はゼロです。

係数体と、DAG の計算方法は `config.py` で指定します。

```python
HOMOLOGY_COEFF_FIELD = "Q"            # 既定値：厳密な有理数係数。2 以上 46337 以下の素数も可
DAG_PERSISTENCE_BACKEND = "boundary"  # "gudhi" にすると従来の C++ simplex tree（DAG・有限体のみ）
```

`"Q"` では整数の列操作でピボットを消去し共通因子を除くので、ホモロジーの係数に浮動小数点近似や大きな素数による代用は入りません（フィルトレーションの値は従来どおり浮動小数点数です）。有限体では必要な逆元だけを計算するため、GUDHI の逆元表の初期化（46337 では高コスト）がなくなります。GUDHI バックエンドは大きな複体を小さな素数で扱う場合に速いことがあります。閉路のあるグラフは常に境界行列を使います。結果は複体・係数体ごとにキャッシュします。

係数体を変えるとバーコードが変わり得ます。大きな素数でも有理数係数の結果が保証されるわけではありません。ひとつの解析ではすべてのグラフで係数体をそろえ、変更後は **04 と後続のステップを再実行してください**（03 の出力は再利用できます）。`"Q"` で 04 が極端に遅い場合は、`HOMOLOGY_COEFF_FIELD = 11`（DAG なら GUDHI バックエンドとの併用も可）が軽い代替ですが、同じ注意が当てはまり、03 や 05 の時間は変わりません。[`benchmarks/benchmark_coefficient_fields.py`](benchmarks/benchmark_coefficient_fields.py) でサンプルグラフ上の係数体・バックエンドの時間を比較できます。

`pdss` の各要素 `[interval, endpoint_pair, weight]` は従来どおりで、pickle には対応する次数の配列 `ibmh_degrees`、係数体 `homology_coeff_field`（`"Q"` または素数）、有限区間のみを扱うことのメタデータ、入力グラフの一覧 `graphs` も保存します。辺のないグラフも空の diagram として保持します。

更新後は、**ステップ 03 と 04 を再実行し、後続のステップも再実行してください**。現在の形式は、マニフェストと距離ゼロの関係に加え、閉路のあるグラフに必要なセルの頂点順序を記録します。空セルの出現時刻が欠落している場合も、ゼロと仮定せずエラーにします。

### 05. persistence diagram から OT distance へ

```bash
python 05_persistence_diagram_to_OT_distance.py
```

- 入力:
  - `intermediate/04_persistence_diagram/latest_persistence_diagram.pkl`
  - `first_input/similarity_matrices/similarity_<id1>_<id2>.csv`
  - 任意: `intermediate/02_reachability_matrix/reachprob_*.csv`
- 出力:
  - `intermediate/05_OT_distance/latest_OT_distance.npy`
  - `intermediate/05_OT_distance/pairwise_OT_distances.csv`
  - `intermediate/05_matching_rankings/OT_real_match_rankings.csv`

reachability matrix がない場合、すべての persistence point の信頼度に `1.0` を使います。

各点の質量は `q * (exp(-birth) + exp(-death))` とし、総和で割る正規化を行いません。OT の目的関数も、平方根を取る前に 2 で割る処理を廃止します。空の PD との比較は、非正規化の質量を用いて従来どおり全質量の削除費用を計算します。

信頼度は点の質量に加え、削除単価の二乗にも掛かります。既定では `q * max((exp(-birth)-exp(-death))^2 / 2, floor_sq)` を用いるため、削除費用には `q` が二度効きます。信頼度の切り詰め、負の対数を使うラベル間コスト、適応的な下限（片方が空の場合は 1）、コンパクトな部分輸送ソルバは変更しません。

変更後は、**ステップ 05 と後続のランキング・クラスタリング・プロファイル計算を再実行してください**。ランキングの輸送質量も非正規化になり、`contrib_sq` は出力する OT スコアの二乗への寄与になります。旧版と新版のスコアは直接比較できません。

reachability matrix は、入力ファイル名に含まれる元の数値 ID と `REACHABILITY_OUTPUT_OFFSET` を使って選択します。OT 行列の行番号、ランキングやクラスタリングのインデックスは、引き続き入力一覧内の位置を表します。元のグラフ ID・ファイル名との対応は `intermediate/05_OT_distance/graph_index.json` に保存します。

#### 無限区間と効果座標による費用

`config.py` の既定値は `INFINITY_ALLOW = True` です。有限区間と無限区間をともに含め、**効果座標**で比較します。04 で無限区間を含むキャッシュを保存し、05 を実行します。

```bash
python 04_simplex_tree_to_persistence_diagram.py
python 05_persistence_diagram_to_OT_distance.py
```

強い直接の因果関係が比較を左右しすぎて、迂回パスや高次の経路構造の違いが見えにくい場合には、有限区間だけを長さ座標で比較する方が、目的に合う振る舞いをする可能性があります。

```bash
python 05_persistence_diagram_to_OT_distance.py --infinity-allow=false
```

この選択では無限区間を除き、有限区間の誕生・消滅時刻を元の座標で比較します。感度を確認するための選択肢であり、クラスタリングの改善を保証するものではありません。パイプライン全体で使う場合は `config.py` を `INFINITY_ALLOW = False` にします。Python のペア比較・行列計算 API も元の図を渡した場合は設定値に従い、`infinity_allow=False` を明示して選べます。ペア比較 API に渡した準備済みの `DiagramArrays` は、上書きしなければその座標モードを保ちます。`--infinity-allow` と `--infinity_allow` の両方の綴りを使えます。

**効果座標は有限区間にも無限区間にも用います。** すべての区間 `[s,t)` を `(exp(-s), exp(-t))` という座標で比較し、`exp(-infinity)=0` とします。点間費用の二乗では `(s-s')^2+(t-t')^2` を `(exp(-s)-exp(-s'))^2+(exp(-t)-exp(-t'))^2` に置き換えます。ラベル費用は変えません。削除単価の二乗は `q * max((exp(-s)-exp(-t))^2 / 2, floor_sq)` です。下限は新しい点間費用に同じ最近傍・中央値の規則を適用して計算し、空の図との比較では従来どおり 1 にします。質量は非正規化の `q * (exp(-s)+exp(-t))` を保ち、削除費用には引き続き `q^2` が効きます。

有限区間と無限区間の間にも輸送できます。特に `(s,T)` は `T` が増えるにつれて、座標費用・質量ともに `(s,infinity)` に近づきます。無限区間の削除費用も有限で、消滅時刻を任意の大きな数で打ち切ることはしません。

解釈と注意点:

- `neglogabs` で変換した因果グラフでは、座標が効果の大きさを表します。従来の長さ座標が効果の比率を重視するのに対し、新しい費用は**効果の絶対差**を重視します。質量の重み付けと合わせ、強い因果関係が共通かどうかにクラスタリングが引っ張られやすくなります。一般の `identity` 重み付きグラフでは因果効果という解釈はできず、指数変換した比較スケールを選ぶことになります。
- 鎖を切り詰めない DAG の 1 次の無限区間は、到達可能性の半順序の被覆関係を記録します。従来は有限 PD が空だった鎖状グラフを区別できる一方、有限区間の特徴の影響が相対的に小さくなることもあります。高次の無限区間も含め、次数は従来どおりまとめて比較します。
- 弱い効果の点は原点に近づきますが、強い効果どうしが拮抗している点も対角線付近に来ます。対角線への近さだけでは、因果効果が弱いとはいえません。正の削除費用下限を保つため、対角線でバーが消える場合の不安定性は解消しません。グラフの変更に対する一般的な安定性を保証するオプションではありません。
- ラベル費用を変えなくても、座標費用に対する相対的な大きさは変わります。負の長さは 1 より大きな効果に対応し、費用と質量が大きくなる場合があります。モード間でスコアを直接比較したり、クラスタリングの閾値を無検討で流用したりしないでください。一回の解析では全グラフに同じモードを使います。
- `MAX_PATH_LENGTH` で鎖を切り詰めると、本来その類を消す鎖が計算されず、見かけの無限区間が生じることがあります。全複体の特徴として解釈する場合は `None` のままにします。区間数が増える分、OT の計算時間とメモリも増えます。

04 は、従来の有限区間だけの `pdss`・`ibmh_degrees` に加え、`pdss_all`・`ibmh_degrees_all` を保存します。**被約**ホモロジーにするため、非空の内部複体では通常の H_0 の無限区間のうち最も早く生まれるものを一つ除きます。内部複体が空なら 1 次の無限区間を追加します。長さゼロの区間は引き続き除外します。`pdss_all` のない古いキャッシュは、既定モードでは 04 の再実行を求めるエラーになります。`infinity_allow=False` を指定すれば読み込めます。03 のマニフェストが現行形式なら、この追加のために 03 を再実行する必要はありません。

モード変更後は 05 と後続のクラスタリング・プロファイルを再実行してください。出力先は共通なので、比較実験では結果を別に保存してください。`latest_OT_distance.json` と時刻付きの JSON に選択したモードを保存します。マッチング CSV の birth/death 列は**元の長さ座標**（無限の消滅時刻は `inf`）を保ち、`cost`・`contrib_sq` は選択したモードで計算します。08 の図は引き続き有限区間のみを長さ座標で描画します。

### 06. OT distance からクラスタリングへ

```bash
python 06_OT_distance_to_clustering.py
```

- 入力:
  - `intermediate/05_OT_distance/latest_OT_distance.npy`
- 出力:
  - `intermediate/06_clustering/clustering.json`
  - `intermediate/06_clustering/clustering.html`
  - `intermediate/06_clustering/clustering_points.csv`
  - `intermediate/06_clustering/clusters.npy`
  - `intermediate/06_clustering/medoid_dict.json`
  - `intermediate/06_clustering/medoids.csv`

### 07. クラスタのプロファイル

```bash
python 07_cluster_profiles.py
```

- 入力:
  - `intermediate/06_clustering/clusters.npy`
  - `intermediate/06_clustering/medoid_dict.json`
  - `intermediate/05_matching_rankings/OT_real_match_rankings.csv`
- 出力:
  - `intermediate/07_cluster_profiles/cluster_XX_match_freq_OT.csv`

#### 共有スコアによるクラスタの説明

`python main.py --skip-plots --shared-scores` で、全グラフ対の実輸送（輸送量 > 10⁻¹²）を保存し、端点対応の共有スコアを集計します。実輸送量を γ、ラベル項を含む単位二乗費用を c、比較する二つの図の総質量を Mᵢ, Mⱼ とすると、共有スコアは `2γ/(Mᵢ+Mⱼ) × exp(−c/τ)` です。

**τ（`--tau`）** は正の費用尺度です。τを小さくすると低費用の対応を重視し、大きくすると輸送量の割合に近い順位になります。c = τ では割引が約0.37です。省略時は正の c の質量割合による重み付き中央値を使い、正の費用がなければ1を使います。

```bash
python main.py --skip-plots --shared-scores --tau 0.25
python 07_cluster_profiles.py --shared-scores --tau 0.5
```

後者は、05で保存した `intermediate/05_matching_rankings/shared_matches.csv` と06で得たクラスタから再集計します。τが変えるのは説明用のスコアと順位です。群内・群間の平均、他区分との差と両方の順位は `intermediate/07_cluster_profiles/shared_rankings.csv` に保存されます。

### 08. persistence diagram の描画

```bash
python 08_persistence_diagram_plotting.py
```

- 入力: `intermediate/04_persistence_diagram/latest_persistence_diagram.pkl`
- 出力: `intermediate/08_diagram_plots/persistence_diagram_*.jpg` または `.html`

## causal-graph wrapper の各ステップ

causal-graph wrapper は、基本処理の前処理と可視化として次のステップを実行します。

- `00_data_to_stddata.py`: `dataset_*.csv` から `std_dataset_*.csv` へ
- `01_stddata_to_adjacency_matrix.py`: 標準化したデータから DirectLiNGAM のweighted causal adjacency matrix へ
- `02_adjacency_matrix_to_reachability_matrix.py`: 対応する標準化データの再標本化・再推定から reachability confidence matrix へ
- `09_causal_graph_plotting.py`: 因果グラフの可視化

ラッパーは、`intermediate/01_adjacency_matrix` をグラフの入力ディレクトリとして `03_csv_to_simplex_tree.py` を呼び出し、続いて共通の基本処理のステップ `04` から `08` を実行します。

LiNGAM の行列では行が終点、列が始点を表すため、ラッパーは `--transpose-adjacency-matrix` を明示的に指定します。これにより、weighted-graph core の入力規約を保ちつつ、iBMH の端点ラベルをステップ 02 の reachability matrix と一致させます。

## 設定

`config.py` を編集すると、パス、グラフの規約、標準化の方法、DirectLiNGAM の設定、鎖の長さの上限（`MAX_PATH_LENGTH`）、OT のランキング、クラスタリング、描画に関する設定を変更できます。

主な設定項目:

- `GRAPH_INPUT_DIR`: weighted-graph core の入力ディレクトリ
- `GRAPH_INPUT_PATTERN`: グラフの CSV ファイル名を選ぶパターン
- `GRAPH_WEIGHT_TRANSFORM`: 基本処理の重みの変換方法。デフォルトは `identity`
- `CAUSAL_GRAPH_WEIGHT_TRANSFORM`: causal-graph wrapper で使う重みの変換方法。デフォルトは `neglogabs`
- `SIMILARITY_MATRIX_DIR`: グラフ対ごとの手入力 similarity CSV
- `SIMILARITY_MATRIX_PATH`: 入力フォルダにCSVがないとき自動使用する、旧形式の共通CSV
- `CAUSAL_SIMILARITY_DIR`: causal wrapper が解決・生成した similarity の保存先
- `LINGAM_BACKEND`: `"fast"`（既定、CPU/Numba）か `"reference"`。`GCMAG_LINGAM_BACKEND` でも指定可能
- `MAX_PATH_LENGTH`: 鎖のステップ数の上限であり、距離による長さの上限ではありません。Eulerian 鎖複体全体を計算するには `None` のままにします。DAG では通常の内部鎖複体と一致します。
- `INFINITY_ALLOW`: 既定値は `True`。無限区間を含め、すべての区間を効果座標で比較します。直接の効果が強く効きすぎる場合は、`False` で有限区間だけを長さ座標で比較できます（05 の説明を参照）。
- `HOMOLOGY_COEFF_FIELD`: `"Q"`（既定値）、または 46337 などの対応する素数
- `DAG_PERSISTENCE_BACKEND`: `"boundary"`（既定値）、または有限体係数の DAG 用の `"gudhi"`
- `MDS_N_COMPONENTS`、`UMAP_N_NEIGHBORS`、`DBSCAN_EPS`、`DBSCAN_MIN_SAMPLES`: クラスタリングに関する設定
- `N_JOBS`: ステップ 01・03・04・05 で使うワーカープロセス数（`-1` で全コア、`1` で逐次実行。環境変数 `GCMAG_N_JOBS` で上書きできます）
- `OT_NUM_ITERMAX`: 厳密 OT ソルバの反復回数の上限。上限に達したペアがあると警告が出ます。その距離は上界にしかならないためです。


### ラベル費用の重み λ

`config.py` の `OT_LABEL_LAMBDA`（既定値 `1.0`）で、始点・終点のラベル費用の二乗和に掛ける正の係数 λ を指定します。ステップ 05 だけ実行する場合は、次のように上書きできます。

```bash
python 05_persistence_diagram_to_OT_distance.py --label-lambda 2.0
```

費用は `座標差の二乗和 + λ × ラベル費用の二乗和` です。有限 PD と指数変換後の PD の両方に適用されます。削除費用の下限もこの点間費用から計算するため、λ の変更は下限にも影響します。λ は有限の正数を指定し、一回の解析では全ペアに同じ値を使います。出力の JSON にも値を保存します。変更後は 05 と後続のクラスタリング・プロファイルを再実行してください。

## 計算時間について

persistence diagram の点数が数百になると、計算時間はステップ 05 が支配します。OT distance はグラフの全ペアについて計算され、1 ペアのコストは diagram の点数のほぼ 2 乗で増えるためです。実装は計算結果を変えずにオーバーヘッドを取り除いています。

- ステップ 05 は、コスト行列を全点対の Python ループではなく numpy のブロードキャストで作り、輸送問題を `(n1+n2) x (n1+n2)` の big-M 形式ではなく、各 diagram の対角線を 1 つの追加ノードにまとめた `(n1+1) x (n2+1)` の形式で解きます。両者の最適値は同じで、変数の数は約 4 分の 1 になります。
- ステップ 03 は、始点ごとに 1 回の深さ優先探索で全終点の鎖を列挙し、最短距離も各頂点を始点とする single-source の探索で計算します。ペアごとの JSON ファイルは語の順序も含めて以前と同一です。
- ステップ 04 は、両方のグラフで疎な境界行列の簡約と clearing 最適化を使います。ペアごとのファイルからのフィルター付き複体の構築は配列演算で行います（face closure・filtration の検査・丸め誤差の補正を全語まとめて処理し、語の少ないファイルは辞書で処理します）。これにより、大きなグラフでもファイルの読み込みが支配的なコストではなくなりました。選択可能な DAG 用 GUDHI バックエンドでは、まとめて挿入する処理を維持しています。
- ステップ 01・03・04・05 は、データセット・グラフ・OT 距離行列の行を並列のワーカープロセスで処理します（`N_JOBS`）。ステップ 04 の処理単位は、合計サイズがほぼ等しくなるようにまとめた端点ペアのファイルの列です（大きなファイルは単独で 1 タスクになります）。ステップ 03 はグラフ数がワーカー数より少ないときに各グラフの始点をワーカーに分配します。そのため、大きなグラフが数個だけでも全コアを使います。各ワーカーは一度に 1 ペア分のコスト行列しか持たないので、数百点の diagram でもメモリは小さく済みます。ワーカープールの起動に 1 秒ほどかかるため、ごく小さい入力ではその分だけ目立ちます。その場合は `N_JOBS = 1` にしてください。
- ワーカーが 1 つのとき `run_persistent_homology_analysis` は従来どおりフィルター付き複体を返します。複数のときは複体がワーカープロセス側にあるため、`trees` の各要素は `[None, pair]` になります。

`MAX_PATH_LENGTH` はただの高速化ではありません。鎖を切り詰めると有限区間が欠けます（閉路のあるグラフでは有限区間の大半が最高次数にあります）。切り詰めた不変量が目的でない限り `None` のままにしてください。

`benchmarks/run_benchmark.py` はランダムなグラフでステップ 03〜05 の時間を測り、同じ入力で 2 つのチェックアウトを比較できます。両者の diagram と OT distance が一致することも確認します。

```bash
python benchmarks/run_benchmark.py --n-vars 14 --n-graphs 60 --baseline-root ../gcmag-baseline
```

Apple M4 Pro（14 コア、64 GB、Python 3.12）で現在のコードを高速化前のバージョンと比較すると、14 頂点・60 グラフで 52.6 秒 → 2.7 秒、16 頂点・40 グラフで 111 秒 → 3.0 秒（密度 0.6）になり、persistence diagram は完全に一致、OT distance の差は 1e-9 以下でした。高速化の大半は単一コアのもので（`--n-jobs 1` でも 2.9 秒と 7.4 秒）、ワーカープールは大きい diagram でさらに 2〜3 倍を上乗せします。

## リポジトリについて

`intermediate/` 内の生成物と `first_input/` 内の非公開の入力データは、サンプルデータとして公開する意図がない限り、ローカルに置いておくことを想定しています。

## ライセンス

GCMagのオープンソースライセンスは未選定です。Fast DirectLiNGAMの出典とライセンスは[通知ファイル](third_party/fast_direct_lingam/NOTICE.md)をご覧ください。

## 回帰テスト

```bash
python -m unittest discover -s tests -v
```

低次の具体的な反例に加え、小さなグラフについて内部境界行列を係数体上で独立に簡約し、実装の結果と比較します。正の重みと負の重みを含む場合の両方を対象にします。閉路のあるグラフ、頂点の順序、長さゼロの辺、辺のないグラフと元の ID の保持、過去の出力ファイルの除外、因果グラフの向き、負閉路の拒否も確認します。

## Credits（開発への貢献）

- **Shunsuke Kano**：GCMag の元となるコードを作成しました。
- **Takeru Asaka**：公開に向けたコードの整備と README の初稿作成に貢献しました。
- **Shunsuke Tada**：デモンストレーションを作成しました。

その後のコードおよびドキュメントの改訂には、OpenAI Codex を利用しています。
