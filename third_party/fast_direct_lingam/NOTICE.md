# Fast DirectLiNGAM attribution

The symmetric causal-order scoring in `gcmag_fast_lingam.py` is adapted from
the DirectLiNGAM implementation accompanying:

Hirofumi Suzuki, *LayeredLiNGAM: A Practical and Fast Method for Learning a
Linear Non-Gaussian Structural Equation Model*, ECML-PKDD 2024.

- Paper: https://ecmlpkdd-storage.s3.eu-central-1.amazonaws.com/preprints/2024/lncs14946/lncs14946216.pdf
- Source release: https://doi.org/10.6084/m9.figshare.25425235.v1
- Archive: `ecml-pkdd-2024.zip`, Figshare file ID `45095002`
- Archive SHA-256: `2272a6394cf8ee321054bc30d7f88f4d8166d7212dbbdb99bd8dfc33748c9582`
- Original functions: `_entropy`, `_diff_mutual_info` (`_base.py`), and
  `_compute_independece_scores` (`_estimates.py`).
- License: [Creative Commons Attribution 4.0 International (CC BY 4.0)](
  https://creativecommons.org/licenses/by/4.0/).

The release metadata credits “Anonymous authors (for blind review purpose)”;
the published paper identifies Hirofumi Suzuki (Fujitsu Limited) as its author.

## GCMag modifications

We extracted the CPU pairwise scoring, cache each standardized column's
entropy, and defer the original fit loop, residual updates, coefficient
estimation and Adaptive Lasso pruning to `lingam.DirectLiNGAM`. Covariance
and variance follow that reference estimator's conventions. Numerical ties,
degenerate scores and prior-knowledge constraints use the reference search.
Numba compilation is lazy and cached; fastmath is disabled.

This integration does not use the LayeredLiNGAM algorithm, its layer thresholds,
the release's alternate regression implementation, or its source/target
adjacency convention. Returned matrices retain LiNGAM's `B[target, source]`.
