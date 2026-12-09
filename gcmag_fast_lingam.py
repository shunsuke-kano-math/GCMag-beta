"""CPU acceleration of DirectLiNGAM's pairwise causal-order search.

The symmetric pair scoring is adapted from the DirectLiNGAM implementation
distributed with Suzuki (ECML-PKDD 2024), DOI 10.6084/m9.figshare.25425235.v1.
See third_party/fast_direct_lingam/NOTICE.md for attribution and modifications.
This is DirectLiNGAM, not the paper's different LayeredLiNGAM estimator.
"""

import numpy as np
from lingam import DirectLiNGAM

try:
    from numba import njit
except ImportError as exc:
    raise ImportError(
        "The fast DirectLiNGAM backend requires numba. Install requirements.txt "
        "or select GCMAG_LINGAM_BACKEND=reference."
    ) from exc


@njit(cache=True)
def _entropy(values):
    """The same maximum-entropy approximation used by lingam.DirectLiNGAM."""
    return (
        (1 + np.log(2 * np.pi)) / 2
        - 79.047 * (np.mean(np.log(np.cosh(values))) - 0.37457) ** 2
        - 7.4129 * np.mean(values * np.exp(-(values ** 2) / 2)) ** 2
    )


@njit(cache=True)
def _pairwise_scores(standardized, covariance, variances):
    """Score each unordered pair once; smaller scores are more exogenous.

    Rows are variables and columns are observations. Numba uses its default
    strict floating-point mode (no fastmath or parallel reductions).
    """
    n_variables = standardized.shape[0]
    scores = np.zeros(n_variables)
    entropies = np.empty(n_variables)
    for i in range(n_variables):
        entropies[i] = _entropy(standardized[i])
    for i in range(n_variables):
        for j in range(i + 1, n_variables):
            ri_j = standardized[i] - covariance[i, j] / variances[j] * standardized[j]
            rj_i = standardized[j] - covariance[i, j] / variances[i] * standardized[i]
            si, sj = np.std(ri_j), np.std(rj_i)
            if si == 0 or sj == 0:
                return np.full(n_variables, np.nan)
            difference = (entropies[j] + _entropy(ri_j / si)) - (
                entropies[i] + _entropy(rj_i / sj)
            )
            scores[i] += min(difference, 0.0) ** 2
            scores[j] += min(-difference, 0.0) ** 2
    return scores


class FastDirectLiNGAM(DirectLiNGAM):
    """DirectLiNGAM with a cached Numba implementation of pairwise scoring.

    Keep lingam's fit loop, residual updates, coefficient estimation, pruning,
    random-state API and B[target, source] convention. Prior knowledge uses the
    reference search so both hard and soft constraints retain their semantics.
    The first nontrivial fit compiles the CPU kernel; subsequent fits reuse it.
    Floating-point reductions can differ; ambiguous or nonfinite scores use
    the reference search rather than resolving a numerical tie differently.
    """

    def _search_causal_order(self, X, U):
        if len(U) < 2 or self._Aknw is not None or X.dtype != np.float64:
            return super()._search_causal_order(X, U)
        values = X[:, U]
        deviations = np.std(values, axis=0)
        if not np.all(np.isfinite(deviations)) or np.any(deviations == 0):
            return super()._search_causal_order(X, U)
        standardized = np.ascontiguousarray(
            ((values - np.mean(values, axis=0)) / deviations).T
        )
        covariance = np.atleast_2d(np.cov(standardized, bias=True))
        variances = np.var(standardized, axis=1)
        scores = _pairwise_scores(standardized, covariance, variances)
        if not np.all(np.isfinite(scores)):
            return super()._search_causal_order(X, U)
        sorted_scores = np.sort(scores)
        tolerance = 1e-12 * max(1.0, np.max(np.abs(scores)))
        if sorted_scores[1] - sorted_scores[0] <= tolerance:
            return super()._search_causal_order(X, U)
        return U[np.argmin(scores)]
