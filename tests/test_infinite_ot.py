"""Essential iBMH bars and their continuous effect-coordinate transport."""
import contextlib
from collections import Counter
import csv
import importlib.util
import io
import json
import math
from pathlib import Path
import pickle
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ibmh_reference import oracle
from test_ibmh import matrix
from test_ot import reference_partial_transport

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

m3 = load('infinity_step03', '03_csv_to_simplex_tree.py')
m4 = load('infinity_step04', '04_simplex_tree_to_persistence_diagram.py')
m5 = load('infinity_step05', '05_persistence_diagram_to_OT_distance.py')


def point(birth, death, q=1.0, label=(0, 1)):
    return [[birth, death], label, math.exp(-birth) + math.exp(-death), q]


def effect_reference(diagram):
    # Reuse an independent partial-transport LP in ordinary Euclidean coordinates.
    return [[[math.exp(-p[0][1]), math.exp(-p[0][0])], *p[1:]] for p in diagram]


class FullBarcodeTests(unittest.TestCase):
    def test_all_bars_against_internal_boundary_oracle(self):
        rng = random.Random(1729)
        cases = [(3, [(0, 1, 1), (1, 2, 2)]),
                 (4, [(0, 1, 1), (1, 3, 1), (0, 2, 1), (2, 3, 2)]),
                 (4, [(a, b, 1) for a in range(4) for b in range(4) if a != b])]
        for cyclic in (False, True):
            for _ in range(20):
                n = rng.choice((3, 4, 5))
                potentials = [rng.randrange(-2, 3) for _ in range(n)]
                edges = [(a, b, rng.choice((.5, 1.5, 2.5)) + potentials[b] - potentials[a])
                         for a in range(n) for b in range(n)
                         if a != b and (cyclic or a < b) and rng.random() < .5]
                cases.append((n, edges))
        with tempfile.TemporaryDirectory() as directory:
            for prime in (2, 11, 46337, 'Q'):
                # The sparse backend also makes full random coverage of the
                # largest prime and exact rational coefficients inexpensive.
                for n, edges in cases:
                    mc = m3.MagnitudeComplex(matrix(n, edges))
                    trees, births = [], []
                    for pair, data in mc.get_all_simplex_trees().items():
                        path = Path(directory) / 'pair.json'
                        path.write_text(json.dumps(data), encoding='utf-8')
                        tree, birth = m4.process_json_to_filtered_complex(
                            path, complex_type=mc.complex_type, endpoint_pair=pair)
                        trees.append([tree, pair])
                        births.append(birth)
                    with patch.object(m4, 'HOMOLOGY_COEFF_FIELD', prime):
                        diagrams, degrees = m4.calculate_persistence_diagrams(
                            [trees], [births], return_degrees=True, include_infinite=True)
                        finite = m4.calculate_persistence_diagrams([trees], [births])[0]
                    actual = Counter((d, p[0][0], p[0][1], p[1])
                                     for p, d in zip(diagrams[0], degrees[0]))
                    with self.subTest(prime=prime, edges=edges):
                        self.assertEqual(actual, Counter(oracle(n, edges, prime=prime)))
                        self.assertEqual(finite, [p for p in diagrams[0] if math.isfinite(p[0][1])])

    def test_parallel_full_cache_and_default_loader(self):
        outputs = []
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            inputs = root / 'inputs'
            inputs.mkdir()
            for i, edges in enumerate([[(0, 1, 1), (1, 2, 1)],
                                       [(0, 1, 1), (1, 2, 1), (2, 0, 1)], []]):
                np.savetxt(inputs / f'graph_{i}.csv', matrix(3, edges), delimiter=',')
            m3.csv_to_simplex_tree(str(inputs), 'graph', str(root / 'complexes'), n_jobs=1)
            for jobs in (1, 2):
                trees, births, diagrams, degrees = m4.run_persistent_homology_analysis(
                    root / 'complexes', True, n_jobs=jobs, include_infinite=True)
                outputs.append((births, diagrams, degrees))
                m4.save_persistent_homology_results(
                    trees, births, diagrams, root / 'pd',
                    graph_metadata=m4.load_graph_manifest(root / 'complexes'),
                    ibmh_degrees=degrees, include_infinite=True)
                self.assertEqual(m5.load_persistence_diagrams(root / 'pd', infinity_allow=True), diagrams)
                self.assertEqual(m5.load_persistence_diagrams(root / 'pd'), diagrams)
                self.assertEqual(m5.load_persistence_diagrams(root / 'pd', infinity_allow=False),
                                 [[p for p in graph if math.isfinite(p[0][1])] for graph in diagrams])
                self.assertEqual(diagrams[2], [])
            self.assertEqual(outputs[0], outputs[1])
            path = root / 'pd' / 'latest_persistence_diagram.pkl'
            with path.open('wb') as file:
                pickle.dump({'pdss': [[]]}, file)
            self.assertEqual(m5.load_persistence_diagrams(root / 'pd', infinity_allow=False), [[]])
            with self.assertRaisesRegex(ValueError, 'rerun step 04'):
                m5.load_persistence_diagrams(root / 'pd')


class EffectOTTests(unittest.TestCase):
    def setUp(self):
        self.similarity = np.array([[1, .8, .2], [.8, 1, .6], [.2, .6, 1]])

    def solve(self, a, b):
        return m5.OT_distance_with_diag_and_conf_return_plan(a, b, self.similarity, infinity_allow=True)

    def test_cli_default_and_explicit_values(self):
        self.assertTrue(m5.parse_args([]).infinity_allow)
        self.assertTrue(m5.parse_args(['--infinity_allow=true']).infinity_allow)
        self.assertFalse(m5.parse_args(['--infinity-allow=false']).infinity_allow)
        self.assertTrue(m5.parse_args(['--infinity-allow']).infinity_allow)

    def test_explicit_false_filters_infinite_bars_and_keeps_raw_coordinates(self):
        p = point(.3, 2)
        mixed = [point(0, math.inf), p]
        arrays = m5.DiagramArrays(mixed, infinity_allow=False)
        self.assertEqual(len(arrays), 1)
        self.assertEqual(arrays[0], p)
        a = m5.OT_distance_with_diag_and_conf_return_plan(mixed, [], self.similarity, infinity_allow=False)[0]
        b = m5.OT_distance_with_diag_and_conf_return_plan([p], [], self.similarity, infinity_allow=False)[0]
        self.assertEqual(a, b)

    def test_default_apis_keep_infinite_bars_and_use_effect_costs(self):
        a = [point(.3, math.inf), point(.2, 2, label=(1, 2))]
        b = [point(.4, math.inf), point(.5, 3, label=(1, 2))]
        prepared = m5.DiagramArrays(a)
        self.assertTrue(prepared.infinity_allow)
        self.assertEqual(len(prepared), 2)
        np.testing.assert_allclose(prepared.cost_births, [math.exp(-.3), math.exp(-.2)])
        self.assertEqual(prepared.cost_deaths[0], 0)
        expected_cost = m5.make_cost_matrix_sq(a, b, self.similarity, infinity_allow=True)
        np.testing.assert_allclose(m5.make_cost_matrix_sq(a, b, self.similarity), expected_cost)
        actual = m5.OT_distance_with_diag_and_conf_return_plan(a, b, self.similarity)[0]
        expected = reference_partial_transport(effect_reference(a), effect_reference(b), self.similarity)
        self.assertAlmostEqual(actual ** 2, expected, places=8)

    def test_costs_weights_and_rankings_keep_original_times(self):
        p, r = point(-.5, math.inf, q=.4), point(.2, 2, q=.7, label=(1, 2))
        arrays = m5.DiagramArrays([p], infinity_allow=True)
        self.assertEqual(arrays[0], p)
        self.assertAlmostEqual(arrays.weights[0], .4 * math.exp(.5))
        self.assertAlmostEqual(arrays.diagonal_costs_sq(.1)[0], .4 * math.exp(1) / 2)
        expected = ((math.exp(.5) - math.exp(-.2)) ** 2 + math.exp(-4)
                    + math.log(.8) ** 2 + math.log(.6) ** 2)
        self.assertAlmostEqual(m5.make_cost_matrix_sq([p], [r], self.similarity, infinity_allow=True)[0, 0], expected)
        distance, gamma, cost, ext, *_ = self.solve([p], [p])
        self.assertEqual(distance, 0)
        rows = m5.topk_real_match_rows(0, 1, arrays, arrays, gamma, cost, ext)
        self.assertEqual(rows[0]['p1_death'], math.inf)
        self.assertEqual(rows[0]['p1_birth'], -.5)

    def test_empty_cases_and_independent_lp(self):
        rng = random.Random(31)
        for _ in range(50):
            diagrams = [[point(rng.uniform(-1, 2), math.inf if rng.random() < .5 else 3 + rng.random(),
                               q=rng.choice((.2, .6, 1)), label=rng.choice(((0, 1), (1, 2))))
                         for _ in range(rng.randrange(4))] for _ in range(2)]
            a, b = diagrams
            distance = self.solve(a, b)[0]
            expected = reference_partial_transport(effect_reference(a), effect_reference(b), self.similarity)
            self.assertAlmostEqual(distance ** 2, expected, places=8)
            self.assertAlmostEqual(distance, self.solve(b, a)[0], places=8)

    def test_finite_death_converges_to_infinite_death(self):
        target = [point(0, math.inf, q=.7)]
        distances = [self.solve([point(0, t, q=.7)], target)[0] for t in (2, 4, 8, 16)]
        self.assertTrue(all(a > b > 0 for a, b in zip(distances, distances[1:])))
        self.assertLess(distances[-1], 2e-4)
        self.assertEqual(self.solve(target, target)[0], 0)

    def test_modes_cannot_be_mixed_and_invalid_intervals_fail(self):
        finite = m5.DiagramArrays([point(0, 1)], infinity_allow=False)
        full = m5.DiagramArrays([point(0, math.inf)], infinity_allow=True)
        with self.assertRaisesRegex(ValueError, 'Cannot mix'):
            m5.make_cost_matrix_sq_from_arrays(finite, full, m5.label_cost_sq_matrix(self.similarity))
        with self.assertRaisesRegex(ValueError, 'mode differs'):
            m5.as_diagram_arrays(finite, True)
        for interval in ((math.nan, 1), (-math.inf, 1), (0, -math.inf), (2, 1), (0, math.nan)):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                m5.DiagramArrays([[interval, (0, 1), 1, 1]], infinity_allow=True)

    def test_parallel_effect_matrix_and_output_metadata(self):
        diagrams = [[], [point(0, math.inf)], [point(.3, 2, q=.5), point(.8, math.inf, label=(1, 2))]]
        outputs = []
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            for jobs in (1, 2):
                root = Path(directory) / str(jobs)
                root.mkdir()
                result = m5.compute_OT_distance_and_save_rankings(
                    diagrams, self.similarity, root / 'D.npy', root / 'rank.csv', root / 'dist.csv',
                    n_jobs=jobs)
                self.assertTrue(np.all(np.isfinite(result)))
                metadata = json.loads((root / 'D.json').read_text())
                self.assertEqual(metadata['coordinate_system'], 'effect')
                self.assertTrue(metadata['infinity_allow'])
                self.assertFalse(metadata['mass_normalized'])
                outputs.append((result, (root / 'rank.csv').read_text(), (root / 'dist.csv').read_text()))
            np.testing.assert_array_equal(outputs[0][0], outputs[1][0])
            self.assertEqual(outputs[0][1:], outputs[1][1:])


if __name__ == '__main__':
    unittest.main()
