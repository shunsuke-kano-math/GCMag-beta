"""Independent internal differential reduction over F_p or Q (using Fraction)."""
import itertools
import math
from fractions import Fraction

def oracle(n, edges, prime=11, max_path_length=None):
    """Reduce the *internal* differential directly, without GUDHI.

    Entries in edges are lengths; zero length edges are legitimate here.
    C_0=0 and every vertex in a chain is distinct, including its endpoints.
    Cycles are allowed, but negative cycles make shortest distances undefined.
    """
    d = [[math.inf] * n for _ in range(n)]
    for a in range(n):
        d[a][a] = 0.0
    for a, b, w in edges:
        d[a][b] = min(d[a][b], float(w))
    for k in range(n):
        for a in range(n):
            for b in range(n):
                d[a][b] = min(d[a][b], d[a][k] + d[k][b])
    if any(d[a][a] < 0 for a in range(n)):
        raise ValueError('Negative cycle in reference input')
    edge_limit = n - 1 if max_path_length is None else min(n - 1, max_path_length)
    if edge_limit < 0:
        raise ValueError('max_path_length must be non-negative')
    cells = []
    for size in range(2, edge_limit + 2):
        for chain in itertools.permutations(range(n), size):
            t = sum(d[a][b] for a, b in zip(chain, chain[1:]))
            if math.isfinite(t):
                cells.append((t, size - 1, chain))
    cells.sort()
    index = {chain: j for j, (_, _, chain) in enumerate(cells)}
    reduced = {}
    pivot_owner = {}
    positive = set()
    bars = []
    for j, (t, degree, chain) in enumerate(cells):
        col = {}
        for i in range(1, len(chain) - 1):
            row = index[chain[:i] + chain[i + 1:]]
            assert row < j, (cells[row], cells[j])
            col[row] = Fraction((-1) ** i) if prime == 'Q' else (-1) ** i % prime
        while col and max(col) in pivot_owner:
            low = max(col)
            previous = reduced[pivot_owner[low]]
            scale = (col[low] / previous[low] if prime == 'Q' else
                     col[low] * pow(previous[low], -1, prime) % prime)
            for row, value in previous.items():
                v = col.get(row, 0) - scale * value
                if prime != 'Q':
                    v %= prime
                if v:
                    col[row] = v
                else:
                    col.pop(row, None)
        reduced[j] = col
        if col:
            low = max(col)
            assert low in positive
            pivot_owner[low] = j
            birth, birth_degree, birth_chain = cells[low]
            if t - birth > 1e-8:
                bars.append((birth_degree, birth, t, (birth_chain[0], birth_chain[-1])))
        else:
            positive.add(j)
    for j in positive - pivot_owner.keys():
        birth, degree, chain = cells[j]
        bars.append((degree, birth, math.inf, (chain[0], chain[-1])))
    return sorted(bars)
