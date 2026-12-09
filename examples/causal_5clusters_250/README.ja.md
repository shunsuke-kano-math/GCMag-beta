# 5種類の因果構造を使うデモ（250個のデータセット）

[English](README.md) · [GCMag の日本語 README](../../README.ja.md)

250個の合成データセットを使って、5種類の因果構造を比較するデモです。既知の DAG と、DirectLiNGAM で推定した DAG の両方について、iBMH に基づくクラスタリングを紹介します。

**[デモのノートブックを見る](causal_5clusters_demo.ja.ipynb)**

ノートブックには、保存済みのグラフ・クラスタリング結果と、MDS・UMAP・DBSCAN の設定比較を収録しています。結果を読むだけなら、計算を再実行する必要はありません。

ローカルでデータ生成とデモを実行する場合は、`requirements.txt` の依存パッケージをインストールし、リポジトリのルートから次を実行してください。

```bash
python examples/causal_5clusters_250/generate.py
python examples/causal_5clusters_250/oracle_dag_demo.py
python examples/causal_5clusters_250/causal_data_demo.py
```

結果は `examples/causal_5clusters_250/results/` に保存されます。パラメータは各スクリプトの `--help` で確認できます。
