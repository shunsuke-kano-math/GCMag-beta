# GCMag Example Data

Explore [six causal regimes and 300 datasets](causal_6clusters_300/README.md#english) in the bilingual interactive demo, or run the notebooks to check the DBSCAN parameter sweep. [日本語の案内](causal_6clusters_300/README.md#日本語)

For an end-to-end demonstration with five causal regimes and 250 synthetic datasets, see [the demonstration guide](causal_5clusters_250/README.md) ([日本語版](causal_5clusters_250/README.ja.md)).

This directory contains small weighted DAGs for checking the core pipeline wiring. They include alternative paths so finite low-degree iBMH bars can occur. Weights are lengths under the core's default identity transform.

To compute persistence diagrams and OT distances for the three graphs, copy the files into `first_input/` and run steps 03–05.

```bash
mkdir -p first_input
cp -R examples/weighted_graph first_input/
cp -R examples/similarity_matrices first_input/
cp examples/label.txt first_input/
python main.py --only 03 04 05
```


`similarity_matrices/` contains one CSV per graph pair. The three files initially share the same vertex similarities; edit them separately to use different pair costs.

To use the single shared example instead, run `python main.py --only 03 04 05 --similarity-matrix examples/similarity_matrix.csv` after copying the graph and label files. Pair similarity files are not needed in this mode.
