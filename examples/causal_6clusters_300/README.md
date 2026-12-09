# GCMag · Causal DAG clustering

[日本語](#日本語) · [English](#english)

## 日本語

**[対話型デモを開く](index.html#ja)** · [実行結果付きノートブック](demo.ja.ipynb)

6種類のDAGから各50個、計300個の観測データセットを生成し、各データから推定した因果DAGをクラスタリングした例です。頂点ラベル類似度を変えると、元の6クラスの復元がどう変わるかを比較できます。GitHubで読む場合はノートブックを開いてください。対話型の図は `index.html` をダウンロードしてブラウザーで開くと、オフラインでも操作できます。ページ上部で言語を切り替えられます。

| 頂点ラベル類似度 s | 調整ランド指数（ARI） | クラスタ数 | ノイズ点数 |
|---:|---:|---:|---:|
| 0.2 | 1.0000 | 6 | 0 |
| 0.7 | 1.0000 | 6 | 0 |
| 1 | 0.7703 | 7 | 1 |

**保存座標から結果を再現する。** 同じフォルダにある `results.json` に、生成用DAGの辺、条件別の座標・ラベル、実験設定、集計結果を収録しています。次のコマンドをこのフォルダで実行し、ノートブックの全セルを実行すると、DBSCANを再計算できます。3種類の頂点ラベル類似度 × 8通りの eps × 3通りの min_samples の全72設定で、ARI・クラスタ数・ノイズ点数を元の記録と照合します。

```bash
python -m pip install jupyterlab numpy pandas matplotlib scikit-learn
python -m jupyterlab demo.ja.ipynb
```

**観測データの生成から試す。** GCMag本体の環境を整え、このフォルダから下記を実行してください。各テンプレートから50データセットを生成し、DirectLiNGAM、100回のブートストラップ、有理数係数のiBMH、OT、UMAP、DBSCANを順に実行します。出力先には新しいディレクトリを指定します。結果はその中の `summary.csv` と `points.csv` で確認できます。短く試すには `--n-per-template 3 --bootstraps 5` を追加してください。新しく生成した実験の数値は上表と異なる場合があります。[GCMag本体のセットアップ](../../README.ja.md)

```bash
python run_experiment.py --out runs/cohort300
```

## English

**[Open the interactive demo](index.html#en)** · [Notebook with saved outputs](demo.en.ipynb)

Each of six DAG templates generated 50 observational datasets. The experiment clusters the 300 inferred causal DAGs and compares recovery of the planted classes at three vertex-label similarities. On GitHub, open the notebook to see the figures. For interactive charts, download `index.html` and open it locally in a browser. It works offline and has a language switch at the top.

| Vertex-label similarity s | Adjusted Rand index (ARI) | Clusters | Noise points |
|---:|---:|---:|---:|
| 0.2 | 1.0000 | 6 | 0 |
| 0.7 | 1.0000 | 6 | 0 |
| 1 | 0.7703 | 7 | 1 |

**Reproduce the results from saved coordinates.** The adjacent `results.json` contains the template edges, coordinates and labels for each condition, experimental settings and summaries. From this directory, launch the notebook and run all cells. It recomputes DBSCAN and compares ARI, cluster count and noise count with the stored results across all 72 settings (three similarities, eight eps values and three min_samples values).

```bash
python -m pip install jupyterlab numpy pandas matplotlib scikit-learn
python -m jupyterlab demo.en.ipynb
```

**Run a fresh experiment.** Set up the GCMag environment and run the command below from this directory. It generates 50 datasets per template and runs DirectLiNGAM, 100 bootstrap resamples, rational-coefficient iBMH, OT, UMAP and DBSCAN. Choose a new output directory. Read the resulting `summary.csv` and `points.csv` there. For a smaller trial, add `--n-per-template 3 --bootstraps 5`. Results from newly generated data can differ from the table above. [GCMag setup](../../README.md)

```bash
python run_experiment.py --out runs/cohort300
```
