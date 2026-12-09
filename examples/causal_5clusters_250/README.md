# Five causal regimes (250 datasets)

[日本語版](README.ja.md) · [GCMag README](../../README.md)

This demo compares five causal graph structures using 250 synthetic datasets. It shows iBMH-based clustering from both known DAGs and DAGs estimated with DirectLiNGAM.

**[View the demonstration notebook (Japanese)](causal_5clusters_demo.ja.ipynb)**

The notebook contains saved graphs, clustering results, and a comparison of MDS, UMAP, and DBSCAN settings. Reading the saved results does not require rerunning the calculations.

To generate data and run the local demos, execute these commands from the repository root after installing `requirements.txt`:

```bash
python examples/causal_5clusters_250/generate.py
python examples/causal_5clusters_250/oracle_dag_demo.py
python examples/causal_5clusters_250/causal_data_demo.py
```

Results are saved under `examples/causal_5clusters_250/results/`. Use each script's `--help` option for parameters.
