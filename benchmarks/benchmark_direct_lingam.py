"""Compare CPU DirectLiNGAM backends, including order/edge/coefficient parity.

Example: python benchmarks/benchmark_direct_lingam.py --samples 8000 --features 9
The first fast fit (JIT compilation or cache load) is timed separately.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcmag_causal import build_direct_lingam_model


def benchmark(values, repeats=5, seed=40):
    values = np.asarray(values, dtype=float)
    records = []
    with threadpool_limits(limits=1):
        start = time.perf_counter()
        build_direct_lingam_model(seed, backend='fast').fit(values)
        first_fast_fit = time.perf_counter() - start
        for repeat in range(repeats):
            models, times = {}, {}
            # Alternate execution order to reduce warm-cache/order bias.
            backends = ('reference', 'fast') if repeat % 2 == 0 else ('fast', 'reference')
            for backend in backends:
                start = time.perf_counter()
                models[backend] = build_direct_lingam_model(seed, backend=backend).fit(values)
                times[backend] = time.perf_counter() - start
            reference, fast = models['reference'], models['fast']
            expected, actual = reference.adjacency_matrix_, fast.adjacency_matrix_
            records.append({
                'repeat': repeat, 'seconds': times,
                'same_causal_order': list(reference.causal_order_) == list(fast.causal_order_),
                'same_edges': bool(np.array_equal(expected != 0, actual != 0)),
                'max_abs_coefficient_difference': float(np.max(np.abs(expected - actual))),
                'coefficient_allclose': bool(np.allclose(expected, actual, rtol=1e-10, atol=1e-10)),
            })
    medians = {backend: float(np.median([r['seconds'][backend] for r in records])) for backend in ('reference', 'fast')}
    return {
        'shape': list(values.shape), 'repeats': repeats, 'seed': seed, 'blas_threads': 1,
        'first_fast_fit_seconds': first_fast_fit,
        'first_fit_scope': 'Includes Numba compilation or cached-kernel loading; excluded from steady-state medians.',
        'median_seconds': medians, 'steady_state_speedup': medians['reference'] / medians['fast'],
        'all_parity_checks_passed': all(r['same_causal_order'] and r['same_edges'] and r['coefficient_allclose'] for r in records),
        'records': records,
        'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                        **{name: importlib.metadata.version(name) for name in ('numpy', 'scikit-learn', 'lingam', 'numba')}},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=8000)
    parser.add_argument('--features', type=int, default=9)
    parser.add_argument('--seed', type=int, default=40)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--input-csv', type=Path, help='Optional numeric CSV with a header, instead of synthetic data')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or args.samples < 2 or args.features < 1:
        parser.error('repeats/features must be positive and samples must be at least 2')
    if args.input_csv:
        values = pd.read_csv(args.input_csv).to_numpy(dtype=float)
    else:
        rng = np.random.default_rng(args.seed)
        weights = np.tril(rng.uniform(.2, .8, (args.features, args.features)), -1)
        weights *= rng.choice([-1, 1], weights.shape)
        values = np.linalg.solve(np.eye(args.features) - weights, rng.laplace(size=(args.samples, args.features)).T).T
        values = values[:, rng.permutation(args.features)]
    result = benchmark(values, args.repeats, args.seed)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n', encoding='utf-8')
    print(text)
    return 0 if result['all_parity_checks_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
