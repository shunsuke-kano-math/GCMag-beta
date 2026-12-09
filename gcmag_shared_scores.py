"""Cluster-level endpoint rankings from complete real-to-real transport plans."""
from math import comb

import numpy as np
import pandas as pd


MATCH_COLUMNS = ["i", "j", "s1", "t1", "s2", "t2", "mass_fraction", "cost_sq"]


def real_matches(i, j, left, right, plan, cost_sq):
    """Canonical endpoint order retains direction within each graph."""
    if plan is None:
        return []
    rows, cols = np.where(plan[:-1, :-1] > 1e-12)
    total = left.weights.sum() + right.weights.sum()
    matches = []
    for r, c in zip(rows, cols):
        a, b = sorted(((left.sources[r], left.targets[r]), (right.sources[c], right.targets[c])))
        matches.append((i, j, *a, *b, 2 * plan[r, c] / total, cost_sq[r, c]))
    return matches


def shared_rankings(matches, clusters, tau=None):
    """Return (tau, table). All distinct graph pairs count in group means.

    Negative cluster labels denote noise. Automatic tau uses all positive
    real-match costs weighted by their mass fractions, including noise pairs.
    With no positive costs the score is independent of tau and we use 1.
    """
    df = matches.loc[:, MATCH_COLUMNS].copy()
    if tau is None:
        positive = df[df.cost_sq > 0].sort_values("cost_sq")
        tau = 1.0
        if len(positive):
            acc = positive.mass_fraction.cumsum().to_numpy()
            tau = float(positive.cost_sq.iloc[np.searchsorted(acc, acc[-1] / 2)])
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be positive and finite")
    labels = np.asarray(clusters)
    i, j = df.i.to_numpy(dtype=int), df.j.to_numpy(dtype=int)
    if np.any(i < 0) or np.any(j >= len(labels)) or np.any(i >= j):
        raise ValueError("Expected graph positions 0 <= i < j < number of labels")
    ids, sizes = np.unique(labels[labels >= 0], return_counts=True)
    counts = {f"K{int(k)+1}": comb(int(n), 2) for k, n in zip(ids, sizes)}
    counts["between"] = comb(int(sizes.sum()), 2) - sum(counts.values())
    counts = {k: n for k, n in counts.items() if n}
    df["group"] = [f"K{a+1}" if a == b else "between" for a, b in zip(labels[i], labels[j])]
    df = df[(labels[i] >= 0) & (labels[j] >= 0)].copy()
    df["score"] = df.mass_fraction * np.exp(-df.cost_sq.astype(float) / tau)
    ends = ["s1","t1","s2","t2"]
    columns = ["group", *ends, "pair_count", "mean_score", "excess", "score_rank", "excess_rank"]
    if df.empty:
        return tau, pd.DataFrame(columns=columns)
    sums = df.groupby([*ends,"group"]).score.sum().unstack()
    means = sums.reindex(columns=counts).fillna(0).div(pd.Series(counts))
    parts = []
    for group in counts:
        observed = sums[group].notna() if group in sums else np.zeros(len(means), dtype=bool)
        part = means.loc[observed, [group]].rename(columns={group: "mean_score"}).copy()
        part["excess"] = part.mean_score - means.drop(columns=group).max(axis=1)
        part["group"], part["pair_count"] = group, counts[group]
        part = part.reset_index().sort_values(["mean_score", *ends], ascending=[False, True, True, True, True])
        part["score_rank"] = np.arange(1,len(part)+1)
        part = part.sort_values(["excess","score_rank"], ascending=[False,True])
        part["excess_rank"] = np.arange(1,len(part)+1) if len(counts)>1 else np.nan
        parts.append(part.sort_values("score_rank"))
    return tau, pd.concat(parts, ignore_index=True)[columns]
