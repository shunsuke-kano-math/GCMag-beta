"""Compare step 04 over F_11, F_46337 and exact Q on reproducible graphs.

Run from the repository root:
    python benchmarks/benchmark_coefficient_fields.py --json results.json

Step 03 and warm-up calls are outside the timings. Each timed call reads and
builds fresh complexes, so the persistence-result cache cannot hide work.
One worker is used; the backend/field order rotates between repetitions.
GUDHI/46337 is deliberately omitted because its repeated initialization is
very slow. Run with --slow-gudhi to include it on the six-vertex DAG only.
"""
import argparse
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import platform
import statistics
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_graph(n, kind):
    rng = np.random.default_rng(19)
    graph = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            if a != b and (kind == 'cyclic' or a < b):
                if kind != 'random' or rng.random() < .35:
                    graph[a, b] = (float(rng.uniform(.1, 2)) if kind == 'random' else
                                   1 if kind == 'cyclic' else .8 + .3 * (b - a))
    return graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--json', type=Path)
    parser.add_argument('--slow-gudhi', action='store_true')
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('--repeat must be positive')
    m3 = load('coefficient_benchmark_03', '03_csv_to_simplex_tree.py')
    m4 = load('coefficient_benchmark_04', '04_simplex_tree_to_persistence_diagram.py')
    import gudhi
    result = {'python': platform.python_version(), 'gudhi': gudhi.__version__,
              'n_jobs': 1, 'repeat': args.repeat, 'cases': []}
    fixtures = [('dag_6', 6, 'dag'), ('dag_12', 12, 'dag'), ('dag_16', 16, 'dag'),
                ('random_dag_20', 20, 'random'), ('cyclic_6', 6, 'cyclic')]
    with tempfile.TemporaryDirectory() as directory:
        for name, n, kind in fixtures:
            graph = make_graph(n, kind)
            inputs = Path(directory) / name / 'input'
            inputs.mkdir(parents=True)
            np.savetxt(inputs / 'graph_0.csv', graph, delimiter=',')
            output = inputs.parent / 'complexes'
            with redirect_stdout(io.StringIO()):
                m3.csv_to_simplex_tree(str(inputs), 'graph', str(output), n_jobs=1)
            modes = [('boundary', 11), ('boundary', 46337), ('boundary', 'Q')]
            if kind != 'cyclic':
                modes.append(('gudhi', 11))
            times = {f'{backend}_{field}': [] for backend, field in modes}
            barcodes = {}

            def run(backend, field):
                with patch.object(m4, 'HOMOLOGY_COEFF_FIELD', field), patch.object(
                        m4, 'DAG_PERSISTENCE_BACKEND', backend), redirect_stdout(io.StringIO()):
                    start = time.perf_counter()
                    _, _, pd, degrees = m4.run_persistent_homology_analysis(output, True, n_jobs=1)
                    elapsed = time.perf_counter() - start
                return elapsed, (pd, degrees)

            for backend, field in modes:
                run(backend, field)
            for iteration in range(args.repeat):
                order = modes[iteration % len(modes):] + modes[:iteration % len(modes)]
                for backend, field in order:
                    key = f'{backend}_{field}'
                    elapsed, barcode = run(backend, field)
                    times[key].append(elapsed)
                    barcodes[key] = barcode
            if args.slow_gudhi and name == 'dag_6':
                times['gudhi_46337'] = []
                for _ in range(args.repeat):
                    elapsed, barcode = run('gudhi', 46337)
                    times['gudhi_46337'].append(elapsed)
                    barcodes['gudhi_46337'] = barcode
            if kind != 'cyclic' and barcodes['gudhi_11'] != barcodes['boundary_11']:
                raise RuntimeError(f'Backend mismatch on {name} over F_11')
            if 'gudhi_46337' in barcodes and barcodes['gudhi_46337'] != barcodes['boundary_46337']:
                raise RuntimeError(f'Backend mismatch on {name} over F_46337')
            row = {'name': name, 'vertices': n, 'edges': int(np.count_nonzero(graph)),
                   'times': {key: {'seconds': values, 'median': statistics.median(values)}
                             for key, values in times.items()},
                   'equal_barcodes_in_this_fixture': all(b == barcodes['boundary_11']
                                                       for b in barcodes.values())}
            result['cases'].append(row)
            print(json.dumps(row), flush=True)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
