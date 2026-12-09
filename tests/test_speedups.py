"""The faster implementations must reproduce the original computations exactly."""

import contextlib
import importlib.util
import io
import itertools
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m3 = load('speed_step03', '03_csv_to_simplex_tree.py')
m4 = load('speed_step04', '04_simplex_tree_to_persistence_diagram.py')
m5 = load('speed_step05', '05_persistence_diagram_to_OT_distance.py')

try:
    import ot
    POT_AVAILABLE = True
except ImportError:  # pragma: no cover
    POT_AVAILABLE = False


def random_matrix(rng, n, cyclic, density=0.6):
    matrix = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            if a == b or (not cyclic and b < a) or rng.random() >= density:
                continue
            # Lengths in (0.05, 1.6) after -log(abs(w)); cyclic graphs stay positive.
            matrix[a, b] = rng.uniform(0.2, 0.95 if cyclic else 1.2)
    return matrix


def random_enriched_diagrams(rng, n_diagrams, n_vars, max_points):
    diagrams = []
    for index in range(n_diagrams):
        items = []
        for _ in range(0 if index == 0 else rng.randrange(1, max_points + 1)):
            birth = rng.uniform(-1, 3)
            death = birth + rng.uniform(0.01, 2)
            source, target = rng.sample(range(n_vars), 2)
            items.append([[birth, death], (source, target), float(np.exp(-birth) + np.exp(-death)),
                          float(rng.choice([1.0, 0.5, 0.25]))])
        diagrams.append(items)
    similarity = np.array([[rng.uniform(0.05, 1.0) for _ in range(n_vars)] for _ in range(n_vars)])
    similarity = (similarity + similarity.T) / 2
    np.fill_diagonal(similarity, 1.0)
    return diagrams, similarity


def reference_cost_matrix_sq(diagram_1, diagram_2, similarity_matrix, eps=1e-12):
    """The original double loop of step 05."""
    cost = np.zeros((len(diagram_1), len(diagram_2)))
    for i, (interval_1, label_1, *_rest) in enumerate(diagram_1):
        for j, (interval_2, label_2, *_rest) in enumerate(diagram_2):
            dx = interval_1[0] - interval_2[0]
            dy = interval_1[1] - interval_2[1]
            s = np.clip(abs(similarity_matrix[label_1[0], label_2[0]]), eps, 1.0)
            t = np.clip(abs(similarity_matrix[label_1[1], label_2[1]]), eps, 1.0)
            cost[i, j] = dx * dx + dy * dy + ((-np.log(s)) ** 2 + (-np.log(t)) ** 2)
    return cost


def big_m_transport(diagram_1, diagram_2, similarity_matrix, bigM_factor=1000.0):
    """The former (n1+n2) x (n1+n2) formulation with big-M penalties, unnormalized masses."""
    n1, n2 = len(diagram_1), len(diagram_2)
    cost_xy = reference_cost_matrix_sq(diagram_1, diagram_2, similarity_matrix)
    floor_sq = float(np.median(np.concatenate([cost_xy.min(axis=1), cost_xy.min(axis=0)])))
    w1 = m5.calculate_weights(diagram_1)
    w2 = m5.calculate_weights(diagram_2)
    d1 = m5.diagonal_costs_sq(diagram_1, floor_sq, infinity_allow=False)
    d2 = m5.diagonal_costs_sq(diagram_2, floor_sq, infinity_allow=False)
    big_m = float(bigM_factor * max(1.0, cost_xy.max(), floor_sq))
    cost = np.zeros((n1 + n2, n2 + n1))
    cost[:n1, :n2] = cost_xy
    cost[:n1, n2:] = big_m
    np.fill_diagonal(cost[:n1, n2:], d1)
    cost[n1:, :n2] = big_m
    np.fill_diagonal(cost[n1:, :n2], d2)
    gamma = ot.emd(np.concatenate([w1, w2]), np.concatenate([w2, w1]), cost)
    return float(np.sqrt(max(np.sum(gamma * cost), 0.0)))


class EnumerationTests(unittest.TestCase):
    def test_all_pairs_enumeration_matches_per_pair_search(self):
        rng = random.Random(3)
        transform = m3.get_weight_transform('neglogabs')
        for cyclic, n, limit in [(False, 9, None), (True, 6, None), (False, 8, 3), (True, 5, 2),
                                 (True, 5, 1), (False, 7, 0)]:
            mc = m3.MagnitudeComplex(random_matrix(rng, n, cyclic), max_path_length=limit,
                                     adjacency_matrix_processing_function=transform)
            expected = {}
            for a, b in itertools.permutations(mc.chosen_vertices, 2):
                tree = mc.get_simplex_tree(a, b)
                if tree:
                    expected[a, b] = tree
            with self.subTest(cyclic=cyclic, n=n, limit=limit):
                self.assertEqual(bool(expected), limit != 0)
                self.assertEqual(mc.get_all_simplex_trees(), expected)

    def test_single_source_distances_match_pairwise_queries(self):
        rng = random.Random(5)
        for case in range(10):
            n = 7
            potentials = [rng.randrange(-4, 5) for _ in range(n)]
            matrix = np.zeros((n, n))
            for a in range(n):
                for b in range(n):
                    if a != b and rng.random() < 0.5:
                        matrix[a, b] = rng.randrange(1, 5) + potentials[b] - potentials[a] or 1
            graph = m3.WeightedDiGraph(matrix)
            expected = np.array([[0.0 if a == b else graph.get_distance(a, b) for b in range(n)] for a in range(n)])
            with self.subTest(case=case):
                np.testing.assert_array_equal(graph.compute_distance_matrix(graph.chosen_vertices, graph.graph), expected)


class OTTests(unittest.TestCase):
    def test_vectorized_cost_matrix_equals_reference_loop(self):
        rng = random.Random(11)
        diagrams, similarity = random_enriched_diagrams(rng, 6, 7, 15)
        for d1, d2 in itertools.combinations(diagrams[1:], 2):
            np.testing.assert_array_equal(
                m5.make_cost_matrix_sq(d1, d2, similarity, infinity_allow=False), reference_cost_matrix_sq(d1, d2, similarity))

    def test_diagram_arrays_reproduce_weights_and_entries(self):
        rng = random.Random(12)
        diagrams, _ = random_enriched_diagrams(rng, 3, 6, 10)
        arrays = m5.DiagramArrays(diagrams[2])
        np.testing.assert_array_equal(arrays.weights, m5.calculate_weights(diagrams[2]))
        np.testing.assert_array_equal(arrays.diagonal_costs_sq(0.3), m5.diagonal_costs_sq(diagrams[2], 0.3))
        self.assertEqual(len(arrays), len(diagrams[2]))
        self.assertEqual(arrays[1], [list(diagrams[2][1][0]), tuple(diagrams[2][1][1]), *diagrams[2][1][2:]])

    @unittest.skipUnless(POT_AVAILABLE, 'POT is required')
    def test_compact_transport_matches_big_m_formulation(self):
        rng = random.Random(13)
        diagrams, similarity = random_enriched_diagrams(rng, 8, 6, 12)
        for d1, d2 in itertools.combinations(diagrams, 2):
            distance, gamma, cost_xy, cost_ext, *_ = m5.OT_distance_with_diag_and_conf_return_plan(d1, d2, similarity, infinity_allow=False)
            if not d1 or not d2:
                self.assertIsNone(gamma)
                continue
            self.assertEqual(gamma.shape, (len(d1) + 1, len(d2) + 1))
            self.assertAlmostEqual(distance, big_m_transport(d1, d2, similarity), places=9)
            self.assertAlmostEqual(float(np.sum(gamma * cost_ext)), distance ** 2, places=9)

    @unittest.skipUnless(POT_AVAILABLE, 'POT is required')
    def test_parallel_distance_matrix_equals_sequential(self):
        rng = random.Random(14)
        diagrams, similarity = random_enriched_diagrams(rng, 9, 6, 10)
        results = {}
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            for n_jobs in (1, 2):
                base = Path(directory) / f'jobs{n_jobs}'
                base.mkdir()
                results[n_jobs] = m5.compute_OT_distance_and_save_rankings(
                    diagrams, similarity, str(base / 'D.npy'), str(base / 'rank.csv'), str(base / 'dist.csv'),
                    n_jobs=n_jobs)
                results[f'files{n_jobs}'] = ((base / 'rank.csv').read_text(), (base / 'dist.csv').read_text())
        np.testing.assert_array_equal(results[1], results[2])
        self.assertEqual(results['files1'], results['files2'])
        self.assertEqual(m5._balanced_row_batches(5, 2), [[0, 1], [2, 3, 4]])
        self.assertEqual(sum(m5._balanced_row_batches(40, 7), []), list(range(40)))


class ParallelPipelineTests(unittest.TestCase):
    def test_parallel_steps_03_and_04_match_sequential(self):
        rng = random.Random(21)
        graphs = [random_matrix(rng, 6, cyclic) for cyclic in (False, True, False)] + [np.zeros((4, 4))]
        outputs = {}
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            inputs = Path(directory) / 'inputs'
            inputs.mkdir()
            for index, graph in enumerate(graphs):
                np.savetxt(inputs / f'graph_{index}.csv', graph, delimiter=',')
            for n_jobs in (1, 2):
                output = Path(directory) / f'jobs{n_jobs}'
                m3.csv_to_simplex_tree(str(inputs), 'graph', str(output), n_jobs=n_jobs,
                                       adjacency_matrix_processing_function=m3.get_weight_transform('neglogabs'))
                files = {path.name: json.loads(path.read_text(encoding='utf-8')) for path in output.glob('*.json')}
                trees, births, diagrams, degrees = m4.run_persistent_homology_analysis(output, True, n_jobs=n_jobs)
                outputs[n_jobs] = (files, births, diagrams, degrees, [[pair for _, pair in g] for g in trees])
        self.assertEqual(outputs[1], outputs[2])
        self.assertTrue(any(outputs[1][2]))

    def test_single_graph_is_split_among_workers_without_changing_files(self):
        rng = random.Random(22)
        outputs = {}
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            inputs = Path(directory) / 'inputs'
            inputs.mkdir()
            np.savetxt(inputs / 'graph_0.csv', random_matrix(rng, 7, True), delimiter=',')
            for n_jobs in (1, 3):  # one graph, three workers: three source chunks per graph
                output = Path(directory) / f'jobs{n_jobs}'
                m3.csv_to_simplex_tree(str(inputs), 'graph', str(output), n_jobs=n_jobs,
                                       adjacency_matrix_processing_function=m3.get_weight_transform('neglogabs'))
                outputs[n_jobs] = ({path.name: path.read_bytes() for path in output.glob('*.json')},
                                   m4.load_graph_manifest(output),
                                   m4.run_persistent_homology_analysis(output, True, n_jobs=n_jobs)[1:])
        self.assertEqual(outputs[1], outputs[3])
        self.assertGreater(len(outputs[1][0]), 1)


if __name__ == '__main__':
    unittest.main()
