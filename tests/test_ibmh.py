import contextlib
from collections import Counter
import importlib.util
import io
import itertools
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ibmh_reference import oracle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import HOMOLOGY_COEFF_FIELD  # noqa: E402


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m2 = load('step02', '02_adjacency_matrix_to_reachability_matrix.py')
m3 = load('step03', '03_csv_to_simplex_tree.py')
m4 = load('step04', '04_simplex_tree_to_persistence_diagram.py')
m5 = load('step05', '05_persistence_diagram_to_OT_distance.py')
wrapper = load('causal_wrapper', 'main_causal.py')


def matrix(n, edges):
    result = np.zeros((n, n))
    for a, b, value in edges:
        result[a, b] = value
    return result


def finite_bars(mc):
    trees, births = [], []
    with tempfile.TemporaryDirectory() as directory:
        for a, b in itertools.permutations(mc.chosen_vertices, 2):
            data = mc.get_simplex_tree(a, b)
            if not data:
                continue
            path = Path(directory) / 'pair.json'
            path.write_text(json.dumps(data), encoding='utf-8')
            tree, birth = m4.process_json_to_filtered_complex(
                path, complex_type=mc.complex_type, endpoint_pair=(a, b),
            )
            trees.append([tree, (a, b)])
            births.append(birth)
    diagrams, degrees = m4.calculate_persistence_diagrams([trees], [births], return_degrees=True)
    return [(degree, interval[0], interval[1], pair)
            for (interval, pair, _), degree in zip(diagrams[0], degrees[0], strict=True)]


def canonical(bars):
    return Counter((n, round(b, 8), round(d, 8), tuple(pair))
                   for n, b, d, pair in bars if math.isfinite(d))


class LowDegreeTests(unittest.TestCase):
    def assert_reference(self, n, edges, transform=None, input_edges=None,
                         prime=HOMOLOGY_COEFF_FIELD, max_path_length=None):
        mc = m3.MagnitudeComplex(matrix(n, edges if input_edges is None else input_edges),
                                 adjacency_matrix_processing_function=transform,
                                 max_path_length=max_path_length)
        with patch.object(m4, 'HOMOLOGY_COEFF_FIELD', prime):
            actual = finite_bars(mc)
        self.assertEqual(canonical(actual), canonical(oracle(
            n, edges, prime=prime, max_path_length=max_path_length,
        )))
        self.assertTrue(all(degree >= 1 and pair[0] != pair[1] for degree, _, _, pair in actual))
        return actual

    def test_empty_and_single_edge_have_no_finite_bars(self):
        self.assertEqual(self.assert_reference(3, []), [])
        self.assertEqual(self.assert_reference(2, [(0, 1, 1)]), [])

    def test_single_internal_vertex(self):
        bars = self.assert_reference(3, [(0, 2, 1), (0, 1, 1), (1, 2, 1)])
        self.assertEqual(canonical(bars), Counter({(1, 1, 2, (0, 2)): 1}))

    def test_multiple_isolated_internal_vertices(self):
        for last_weight in (1, 2):
            with self.subTest(last_weight=last_weight):
                bars = self.assert_reference(4, [(0, 3, 1), (0, 1, 1), (1, 3, 1),
                                                 (0, 2, 1), (2, 3, last_weight)])
                self.assertEqual(canonical(bars), Counter({(1, 1, 2, (0, 3)): 1}))

    def test_finite_second_degree_and_relabeling(self):
        edges = [(0, 1, 1), (1, 3, 1), (0, 2, 1), (2, 3, 1), (1, 2, 1)]
        bars = self.assert_reference(4, edges)
        self.assertIn((2, 2.0, 3.0, (0, 3)), bars)
        labels = [3, 1, 0, 2]
        self.assert_reference(4, [(labels[a], labels[b], w) for a, b, w in edges])

    def test_negative_birth(self):
        bars = self.assert_reference(3, [(0, 2, -1), (0, 1, -2), (1, 2, 3)])
        self.assertEqual(canonical(bars), Counter({(1, -1, 1, (0, 2)): 1}))

    def test_zero_length_after_transform(self):
        edges = [(0, 2, 0.5), (0, 1, 0), (1, 2, 1)]
        bars = self.assert_reference(3, edges, m3.get_weight_transform('neglogabs'),
                                     [(a, b, math.exp(-w)) for a, b, w in edges])
        self.assertEqual(canonical(bars), Counter({(1, 0.5, 1, (0, 2)): 1}))

    def test_zero_shortest_distance_and_vertex_subset(self):
        mc = m3.MagnitudeComplex(matrix(4, [(0, 1, -1), (1, 2, 1), (2, 3, 1)]))
        self.assertEqual(mc.distance_graph.edge_label(0, 2), 0)
        self.assertFalse(mc.distance_graph.graph.has_edge(0, 0))
        subset = m3.MagnitudeComplex(matrix(4, [(0, 2, 1), (2, 3, 1), (0, 3, 1)]),
                                     vertex_subset=[0, 2, 3])
        self.assertEqual(canonical(finite_bars(subset)), Counter({(1, 1, 2, (0, 3)): 1}))

    def test_negative_cycles_rejected_including_disconnected_and_self_loop(self):
        cases = [
            (2, [(0, 1, -2), (1, 0, 1)]),
            (2, [(1, 1, -1)]),
            (4, [(0, 1, 1), (2, 3, -1), (3, 2, -1)]),
        ]
        for n, edges in cases:
            with self.subTest(edges=edges):
                with self.assertRaisesRegex(ValueError, '[Nn]egative cycle'):
                    m3.MagnitudeComplex(matrix(n, edges))
                with self.assertRaisesRegex(ValueError, '[Nn]egative cycle'):
                    oracle(n, edges)

    def test_invalid_augmentation_is_not_silently_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pair.json'
            for data in ({'2': [[1]]}, {'2': [[]], '1': [[1]]}):
                path.write_text(json.dumps(data), encoding='utf-8')
                with self.assertRaises(ValueError):
                    m4.process_json_to_gudhi_simplex_tree(path)

    def test_random_dags_against_internal_boundary(self):
        rng = random.Random(20260929)
        for values in ([1, 2, 3, 4], [-3, -2, -1, 1, 2, 3]):
            for case in range(120):
                edges = [(a, b, rng.choice(values)) for a in range(5) for b in range(a + 1, 5)
                         if rng.random() < 0.55]
                with self.subTest(weights=values, case=case):
                    # Bulk stress coverage uses the small prime; the explicit
                    # examples above exercise the configured default as well.
                    self.assert_reference(5, edges, prime=11)


class CyclicTests(unittest.TestCase):
    assert_reference = LowDegreeTests.assert_reference

    def test_positive_zero_and_signed_nonnegative_cycles_are_supported(self):
        for edges in ([(0, 1, 1), (1, 0, 1)],
                      [(0, 1, -1), (1, 0, 1)],
                      [(0, 1, -1), (1, 0, 2)],
                      [(0, 0, 1), (0, 1, 1)]):
            with self.subTest(edges=edges):
                self.assert_reference(2, edges)
                mc = m3.MagnitudeComplex(matrix(2, edges))
                self.assertFalse(mc.is_dag)
                self.assertEqual(mc.complex_type, 'ordered')
        zero_edges = [(0, 0, 0), (0, 1, 0), (1, 0, 0)]
        self.assert_reference(2, zero_edges, m3.get_weight_transform('neglogabs'),
                              [(a, b, 1) for a, b, _ in zero_edges])
        mixed_edges = [(a, b, 0 if {a, b} == {0, 1} else 1)
                       for a, b in itertools.permutations(range(4), 2)]
        self.assert_reference(4, mixed_edges, m3.get_weight_transform('neglogabs'),
                              [(a, b, math.exp(-w)) for a, b, w in mixed_edges])

    def test_simple_paths_keep_both_orders_without_repeating_endpoints(self):
        edges = [(a, b, 1) for a, b in itertools.permutations(range(4), 2)]
        mc = m3.MagnitudeComplex(matrix(4, edges))
        self.assertEqual(mc.max_path_length, 3)
        paths = mc.all_paths(0, 3)
        self.assertEqual({tuple(path) for path in paths}, {
            (0, 3), (0, 1, 3), (0, 2, 3), (0, 1, 2, 3), (0, 2, 1, 3),
        })
        self.assertTrue(all(len(set(path)) == len(path) for path in paths))
        self.assertEqual(mc.get_support_degrees(0, 0), [])
        self.assertEqual(mc.get_simplex_tree(0, 0), {})
        words = [tuple(word) for batch in mc.get_simplex_tree(0, 3).values() for word in batch]
        self.assertIn((1, 2), words)
        self.assertIn((2, 1), words)

    def test_four_points_retain_the_ordered_cycle_in_top_degree(self):
        edges = [(a, b, 1) for a, b in itertools.permutations(range(4), 2)]
        mc = m3.MagnitudeComplex(matrix(4, edges))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pair.json'
            path.write_text(json.dumps(mc.get_simplex_tree(0, 3)), encoding='utf-8')
            tree, augmentation = m4.process_json_to_filtered_complex(
                path, complex_type='ordered', endpoint_pair=(0, 3),
            )
            self.assertEqual(augmentation, 1)
            for prime in (11, 46337):
                with self.subTest(prime=prime):
                    persistence = tree.persistence(
                        homology_coeff_field=prime, persistence_dim_max=True,
                    )
                    self.assertIn((1, (3.0, math.inf)), persistence)
                    self.assertIn((3, 3.0, math.inf, (0, 3)), oracle(4, edges, prime=prime))
                    self.assert_reference(4, edges, prime=prime)

    def test_five_points_have_four_finite_ordered_third_degree_bars_per_pair(self):
        edges = [(a, b, 1) for a, b in itertools.permutations(range(5), 2)]
        for prime in (11, 46337):
            with self.subTest(prime=prime):
                bars = self.assert_reference(5, edges, prime=prime)
                pair_bars = canonical([bar for bar in bars if bar[3] == (0, 4)])
                self.assertEqual(pair_bars, Counter({
                    (1, 1.0, 2.0, (0, 4)): 1,
                    (2, 2.0, 3.0, (0, 4)): 2,
                    (3, 3.0, 4.0, (0, 4)): 4,
                }))

    def test_path_length_limit_truncates_the_same_chain_complex(self):
        edges = [(a, b, 1) for a, b in itertools.permutations(range(5), 2)]
        for limit in (0, 1, 2, 3, 4, 9):
            with self.subTest(limit=limit):
                self.assert_reference(5, edges, max_path_length=limit)

    def test_random_cyclic_inputs_against_independent_internal_boundary(self):
        rng = random.Random(20261010)
        for signed in (False, True):
            for case in range(40):
                potentials = [rng.randrange(-6, 7) for _ in range(5)] if signed else [0] * 5
                weights = {}
                # The directed ring guarantees a cycle in every case. A positive
                # base plus a potential difference cannot create a negative cycle.
                for a in range(5):
                    for b in range(5):
                        if a == b or (b != (a + 1) % 5 and rng.random() >= 0.5):
                            continue
                        base = rng.randrange(1, 5)
                        value = base + potentials[b] - potentials[a]
                        if value == 0:  # Raw CSV zero denotes an absent edge.
                            value += 1
                        weights[a, b] = value
                edges = [(a, b, w) for (a, b), w in weights.items()]
                with self.subTest(signed=signed, case=case):
                    self.assert_reference(5, edges)


class PipelineTests(unittest.TestCase):
    def test_mixed_dag_cyclic_and_empty_inputs_preserve_graph_ids_and_backend(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            base = Path(directory)
            inputs, output, diagrams = base / 'inputs', base / 'complexes', base / 'pd'
            inputs.mkdir()
            graphs = [
                (2, 3, [(0, 2, 1), (0, 1, 1), (1, 2, 1)]),
                (7, 4, [(a, b, 1) for a, b in itertools.permutations(range(4), 2)]),
                (11, 3, []),
            ]
            for graph_id, n, edges in graphs:
                np.savetxt(inputs / f'graph_{graph_id}.csv', matrix(n, edges), delimiter=',')
            m3.csv_to_simplex_tree(str(inputs), 'graph', str(output))
            manifest = json.loads((output / m3.SIMPLEX_MANIFEST_FILENAME).read_text(encoding='utf-8'))
            self.assertEqual(manifest['schema_version'], 2)
            metadata = m4.load_graph_manifest(output)
            self.assertEqual([g['graph_id'] for g in metadata], [2, 7, 11])
            self.assertEqual([g['complex_type'] for g in metadata], ['simplicial', 'ordered', 'simplicial'])
            trees, augmentations, pdss, degrees = m4.run_persistent_homology_analysis(output, True)
            for (_, n, edges), diagram, graph_degrees in zip(graphs, pdss, degrees, strict=True):
                actual = [(degree, interval[0], interval[1], pair)
                          for (interval, pair, _), degree in zip(diagram, graph_degrees, strict=True)]
                self.assertEqual(canonical(actual), canonical(oracle(n, edges)))
            self.assertEqual(pdss[2], [])
            m4.save_persistent_homology_results(trees, augmentations, pdss, diagrams, metadata, degrees)
            loaded, loaded_metadata = m5.load_persistence_diagrams(diagrams, True, infinity_allow=False)
            self.assertEqual(loaded, pdss)
            self.assertEqual(loaded_metadata, metadata)

    def test_schema_one_dag_manifest_remains_readable(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            base = Path(directory)
            edges = [(0, 2, 1), (0, 1, 1), (1, 2, 1)]
            np.savetxt(base / 'graph_4.csv', matrix(3, edges), delimiter=',')
            output = base / 'out'
            m3.csv_to_simplex_tree(str(base), 'graph', str(output))
            manifest_path = output / m3.SIMPLEX_MANIFEST_FILENAME
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            manifest['schema_version'] = 1
            for graph in manifest['graphs']:
                graph.pop('complex_type', None)
            manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
            _, _, pdss, degrees = m4.run_persistent_homology_analysis(output, True)
            actual = [(degree, interval[0], interval[1], pair)
                      for (interval, pair, _), degree in zip(pdss[0], degrees[0], strict=True)]
            self.assertEqual(canonical(actual), canonical(oracle(3, edges)))

    def test_graph_ids_empty_graphs_stale_files_and_saved_metadata(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            base = Path(directory)
            inputs, output, diagrams = base / 'inputs', base / 'simplex', base / 'pd'
            inputs.mkdir()
            triangle = matrix(3, [(0, 2, 1), (0, 1, 1), (1, 2, 1)])
            for index, data in [(4, triangle), (8, np.zeros((3, 3))), (12, triangle)]:
                np.savetxt(inputs / f'graph_{index}.csv', data, delimiter=',')
            m3.csv_to_simplex_tree(str(inputs), 'graph', str(output))
            # An unlisted file from an older run must never become an input.
            (output / 'simplex_tree_99_(0, 2).json').write_text('invalid stale data', encoding='utf-8')
            trees, augmentations, pdss, degrees = m4.run_persistent_homology_analysis(output, True)
            self.assertEqual(len(pdss), 3)
            self.assertEqual(pdss[1], [])
            metadata = m4.load_graph_manifest(output)
            self.assertEqual([g['graph_id'] for g in metadata], [4, 8, 12])
            m4.save_persistent_homology_results(trees, augmentations, pdss, diagrams, metadata, degrees)
            loaded, loaded_metadata = m5.load_persistence_diagrams(diagrams, True, infinity_allow=False)
            self.assertEqual(loaded, pdss)
            self.assertEqual(loaded_metadata, metadata)
            with patch.object(m5, 'load_reachability_matrix', return_value=None) as reader:
                m5.build_confidence_enriched_diagrams(loaded, loaded_metadata)
                self.assertEqual([call.args[0] for call in reader.call_args_list], [4, 8, 12])
            # Rerun with an empty first graph: old pair files remain but are ignored.
            np.savetxt(inputs / 'graph_4.csv', np.zeros((3, 3)), delimiter=',')
            m3.csv_to_simplex_tree(str(inputs), 'graph', str(output))
            self.assertEqual(m4.run_persistent_homology_analysis(output)[2][0], [])

    def test_failed_run_is_not_loaded_as_valid_data(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            base = Path(directory)
            np.savetxt(base / 'graph_0.csv', matrix(2, [(0, 1, -2), (1, 0, 1)]), delimiter=',')
            output = base / 'out'
            with self.assertRaises(ValueError):
                m3.csv_to_simplex_tree(str(base), 'graph', str(output))
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                m4.process_all_simplex_files(output)

    def test_zero_sum_csv_preserves_shape_and_vertices(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'graph.csv'
            expected = matrix(3, [(0, 1, -1), (1, 2, 1)])
            np.savetxt(path, expected, delimiter=',')
            np.testing.assert_array_equal(m3.WeightedDiGraph._csv_to_adjacency_matrix(path, False), expected)

    def test_missing_offset_file_does_not_load_neighbor(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(m5, 'REACHABILITY_OUTPUT_OFFSET', 1):
            np.savetxt(Path(directory) / 'reachprob_4.csv', np.ones((3, 3)), delimiter=',')
            self.assertIsNone(m5.load_reachability_matrix(4, directory))

    def test_causal_wrapper_direction_matches_reachability(self):
        strengths = matrix(3, [(2, 0, 0.5), (1, 0, 0.5), (2, 1, 0.5)])
        reachability = m2.reachability_matrix_from_lingam_adjacency(strengths, 0.01)
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            base = Path(directory)
            np.savetxt(base / 'adjacency_matrix_0.csv', strengths, delimiter=',')
            output = base / 'simplex'
            command = [sys.executable, str(ROOT / wrapper.PIPELINE_STEPS['03'][0]),
                       *wrapper.PIPELINE_STEPS['03'][1:], '--input-dir', str(base), '--output-dir', str(output)]
            subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True, encoding='utf-8')
            pdss = m4.run_persistent_homology_analysis(output)[2]
            self.assertEqual(len(pdss[0]), 1)
            pair = pdss[0][0][1]
            self.assertEqual(pair, (0, 2))
            self.assertEqual(m5.get_confidence_from_label(pair, reachability), 1)

    def test_bundled_examples_are_dags(self):
        for path in (ROOT / 'examples' / 'weighted_graph').glob('*.csv'):
            with self.subTest(path=path.name):
                mc = m3.MagnitudeComplex.from_csv_to_weighted_digraph(path)
                self.assertTrue(mc.graph.number_of_edges())
                self.assertTrue(mc.is_dag)
                self.assertEqual(mc.complex_type, 'simplicial')


if __name__ == '__main__':
    unittest.main()
