"""Exact-Q reduction against independent Fraction arithmetic and GUDHI checks."""
from collections import Counter
import contextlib
from fractions import Fraction
import importlib.util
import io
import itertools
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ordered_complex import OrderedComplex, _coefficient_field, _cancel_rational_pivot
from ibmh_reference import oracle


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m3 = load('rational_step03', '03_csv_to_simplex_tree.py')
m4 = load('rational_step04', '04_simplex_tree_to_persistence_diagram.py')


def fraction_oracle(births):
    """Plain column-order elimination, no clearing, using actual fractions."""
    words = sorted(births, key=lambda word: (births[word], len(word), word))
    indices = {word: i for i, word in enumerate(words)}
    pivots, zeros, bars = {}, set(), []
    for j, word in enumerate(words):
        column = ({indices[word[:i] + word[i + 1:]]: Fraction((-1) ** i)
                   for i in range(len(word))} if len(word) > 1 else {})
        while column and max(column) in pivots:
            low = max(column)
            earlier = pivots[low]
            factor = column[low] / earlier[low]
            for row, value in earlier.items():
                value = column.get(row, Fraction(0)) - factor * value
                if value:
                    column[row] = value
                else:
                    column.pop(row, None)
        if column:
            low = max(column)
            pivots[low] = column
            birth, death = births[words[low]], births[word]
            if death > birth:
                bars.append((len(words[low]) - 1, (birth, death)))
        else:
            zeros.add(j)
    for j in zeros - pivots.keys():
        bars.append((len(words[j]) - 1, (births[words[j]], math.inf)))
    return Counter(bars)


class RationalReductionTests(unittest.TestCase):
    def test_nonunit_pivots_and_coefficients_larger_than_machine_integers(self):
        for a, b in ((2, 3), (-6, 10), (2**150 + 7, 5**72 + 2)):
            column = {5: a, 3: 17, 0: -11}
            previous = {5: b, 2: 19, 0: 23}
            rows = column.keys() | previous.keys()
            expected = {row: Fraction(column.get(row, 0)) - Fraction(a, b) * previous.get(row, 0)
                        for row in rows}
            actual = _cancel_rational_pivot(column.copy(), previous, 5)
            self.assertNotIn(5, actual)
            self.assertTrue(all(isinstance(value, int) for value in actual.values()))
            ratio = Fraction(actual[3]) / expected[3]
            self.assertNotEqual(ratio, 0)
            self.assertTrue(all(Fraction(actual.get(row, 0)) == ratio * expected[row] for row in rows))

    def test_random_filtered_word_complexes_against_fraction_oracle(self):
        rng = random.Random(79)
        for ordered in (False, True):
            for trial in range(35):
                births = {}
                for _ in range(24):
                    word = tuple(rng.sample(range(7), rng.randrange(1, 5)))
                    if not ordered:
                        word = tuple(sorted(word))
                    time = rng.randrange(-2, 5)
                    for size in range(1, len(word) + 1):
                        for face in itertools.combinations(word, size):
                            births[face] = min(births.get(face, math.inf), time)
                with self.subTest(ordered=ordered, trial=trial):
                    complex_ = OrderedComplex(births)
                    self.assertEqual(Counter(complex_.persistence('Q')), fraction_oracle(births))
                    # A cached rational result must not contaminate another field.
                    self.assertEqual(complex_.persistence(2), OrderedComplex(births).persistence(2))
                    self.assertEqual(Counter(complex_.persistence('Q')), fraction_oracle(births))

    def test_projective_plane_torsion_and_finite_intervals(self):
        facets = [(0, 1, 2), (0, 1, 3), (0, 2, 4), (0, 3, 5), (0, 4, 5),
                  (1, 2, 5), (1, 3, 4), (1, 4, 5), (2, 3, 4), (2, 3, 5)]
        births = {face: size - 1 for facet in facets for size in (1, 2, 3)
                  for face in itertools.combinations(facet, size)}
        rational = OrderedComplex(births).persistence('Q')
        self.assertEqual(Counter(rational), fraction_oracle(births))
        self.assertEqual(Counter(rational), Counter({(0, (0, math.inf)): 1,
                                                  (0, (0, 1)): 5, (1, (1, 2)): 10}))
        self.assertNotEqual(rational, OrderedComplex(births).persistence(2))
        for prime in (11, 46337):
            self.assertEqual(rational, OrderedComplex(births).persistence(prime))

    def test_empty_top_dimension_and_validation(self):
        self.assertEqual(OrderedComplex({}).persistence('Q'), [])
        point = OrderedComplex({(0,): -1})
        self.assertEqual(point.persistence('Q'), [(0, (-1, math.inf))])
        self.assertEqual(point.persistence('Q', persistence_dim_max=False), [])
        self.assertEqual(_coefficient_field('Q'), 'Q')
        for field in ('q', 'QQ', '46337', 0, 9, True):
            with self.subTest(field=field), self.assertRaises(ValueError):
                point.persistence(field)

    def test_dag_boundary_backend_agrees_with_gudhi(self):
        rng = random.Random(50)
        for trial in range(20):
            births = {}
            for _ in range(15):
                simplex = tuple(sorted(rng.sample(range(7), rng.randrange(1, 5))))
                time = rng.randrange(-1, 5)
                for size in range(1, len(simplex) + 1):
                    for face in itertools.combinations(simplex, size):
                        births[face] = min(births.get(face, math.inf), time)
            for prime in (2, 11):
                expected = m4.build_gudhi_simplex_tree(births).persistence(
                    homology_coeff_field=prime, persistence_dim_max=True)
                self.assertEqual(Counter(OrderedComplex(births).persistence(prime)), Counter(expected))


class RationalPipelineTests(unittest.TestCase):
    def test_rational_ibmh_matches_internal_differential(self):
        rng = random.Random(71)
        for cyclic in (False, True):
            for trial in range(8):
                graph = np.zeros((5, 5))
                edges = []
                for a in range(5):
                    for b in range(5):
                        if a != b and (cyclic or a < b) and rng.random() < .45:
                            graph[a, b] = rng.randrange(1, 5)
                            edges.append((a, b, graph[a, b]))
                mc = m3.MagnitudeComplex(graph)
                components, augmentations = [], []
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / 'pair.json'
                    for pair, data in mc.get_all_simplex_trees().items():
                        path.write_text(json.dumps(data), encoding='utf-8')
                        tree, delta = m4.process_json_to_filtered_complex(
                            path, complex_type=mc.complex_type, endpoint_pair=pair, backend='boundary')
                        components.append([tree, pair])
                        augmentations.append(delta)
                    with patch.object(m4, 'HOMOLOGY_COEFF_FIELD', 'Q'):
                        actual = Counter((degree, b, d, pair) for b, d, pair, degree
                                         in m4.graph_finite_bars(components, augmentations))
                expected = Counter(bar for bar in oracle(5, edges, prime='Q') if math.isfinite(bar[2]))
                self.assertEqual(actual, expected)

    def test_parallel_rational_results_and_saved_field(self):
        graphs = [np.array([[0, 1, 1], [0, 0, 1], [0, 0, 0]]),
                  np.ones((3, 3)) - np.eye(3), np.zeros((3, 3))]
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            inputs = Path(directory) / 'inputs'
            inputs.mkdir()
            for i, graph in enumerate(graphs):
                np.savetxt(inputs / f'graph_{i}.csv', graph, delimiter=',')
            output = Path(directory) / 'complexes'
            m3.csv_to_simplex_tree(str(inputs), 'graph', str(output), n_jobs=1)
            with patch.object(m4, 'HOMOLOGY_COEFF_FIELD', 'Q'), patch.object(
                    m4, 'DAG_PERSISTENCE_BACKEND', 'boundary'):
                sequential = m4.run_persistent_homology_analysis(output, True, n_jobs=1)
                parallel = m4.run_persistent_homology_analysis(output, True, n_jobs=2)
                self.assertEqual(sequential[1:], parallel[1:])
                saved = Path(directory) / 'pd'
                m4.save_persistent_homology_results(*sequential[:3], output_dir=saved,
                                                   ibmh_degrees=sequential[3])
                with (saved / 'latest_persistence_diagram.pkl').open('rb') as file:
                    self.assertEqual(pickle.load(file)['homology_coeff_field'], 'Q')
            with patch.object(m4, 'HOMOLOGY_COEFF_FIELD', 'Q'), patch.object(
                    m4, 'DAG_PERSISTENCE_BACKEND', 'gudhi'), self.assertRaisesRegex(ValueError, 'rational'):
                m4.run_persistent_homology_analysis(output, n_jobs=2)


if __name__ == '__main__':
    unittest.main()
