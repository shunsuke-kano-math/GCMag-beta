"""Regression checks for bootstrap reachability, sampling, and OT integration."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m2 = load('bootstrap_step02_tests', '02_adjacency_matrix_to_reachability_matrix.py')
m5 = load('bootstrap_step05_tests', '05_persistence_diagram_to_OT_distance.py')


def graph(*edges):
    adjacency = np.zeros((3, 3))
    for source, target, effect in edges:
        adjacency[target, source] = effect
    return adjacency


GRAPHS = [
    graph((0, 1, .01), (1, 2, -.5)),
    graph((0, 1, .009), (1, 2, -.5)),
    graph((2, 0, .7), (0, 1, .4)),
]
EXPECTED = np.array([[1, 2/3, 1/3], [0, 1, 2/3], [1/3, 1/3, 1]])


class BootstrapReachabilityTests(unittest.TestCase):
    def test_frequencies_include_indirect_paths_signs_and_threshold_boundary(self):
        with patch.object(m2, 'estimate_adjacency_matrix', side_effect=GRAPHS) as fit:
            result = m2.bootstrap_reachability_matrix(np.arange(30).reshape(10, 3), 3)
        self.assertEqual(fit.call_count, 3)
        np.testing.assert_allclose(result, EXPECTED)
        # 0->2 exists only in graph 1; it does not appear by averaging edges.
        self.assertEqual(result[0, 2], 1/3)

    def test_samples_complete_rows_with_replacement_and_original_size(self):
        values = np.array([[0, 10, 100], [1, 11, 101], [2, 12, 102]])
        with patch.object(m2, 'estimate_adjacency_matrix', return_value=np.zeros((3, 3))) as fit:
            m2.bootstrap_reachability_matrix(values, 5, random_state=42)
        samples = [call.args[0] for call in fit.call_args_list]
        for sample in samples:
            self.assertEqual(sample.shape, values.shape)
            np.testing.assert_array_equal(sample[:, 1], sample[:, 0] + 10)
            np.testing.assert_array_equal(sample[:, 2], sample[:, 0] + 100)
            self.assertTrue(np.isin(sample[:, 0], values[:, 0]).all())
        self.assertTrue(any(len(np.unique(s[:, 0])) < len(values) for s in samples))

    def test_seed_reproduces_resamples_and_model_seeds(self):
        values = np.arange(60).reshape(20, 3)
        records = []
        for _ in range(2):
            with patch.object(m2, 'estimate_adjacency_matrix', return_value=GRAPHS[0]) as fit:
                m2.bootstrap_reachability_matrix(values, 4, random_state=123)
            records.append([(c.args[0].copy(), c.kwargs['random_state']) for c in fit.call_args_list])
        for (a, seed_a), (b, seed_b) in zip(*records, strict=True):
            np.testing.assert_array_equal(a, b)
            self.assertEqual(seed_a, seed_b)

    def test_failed_replicate_is_not_silently_dropped_or_counted_as_zero(self):
        with patch.object(m2, 'estimate_adjacency_matrix', side_effect=[GRAPHS[0], ValueError('fit failed')]) as fit:
            with self.assertRaisesRegex(RuntimeError, 'replicate 2/3 failed'):
                m2.bootstrap_reachability_matrix(np.ones((10, 3)), 3)
        self.assertEqual(fit.call_count, 2)

    def test_invalid_inputs_fail_before_fitting(self):
        with patch.object(m2, 'estimate_adjacency_matrix') as fit:
            for count in (0, -1, 1.5):
                with self.subTest(count=count), self.assertRaises(ValueError):
                    m2.bootstrap_reachability_matrix(np.ones((10, 3)), count)
            for threshold in (0, -1, np.nan, np.inf):
                with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                    m2.bootstrap_reachability_matrix(np.ones((10, 3)), 3, threshold)
            for values in (np.ones((1, 3)), np.ones((3, 0)), np.array([[1, np.inf], [2, 3]])):
                with self.assertRaises(ValueError):
                    m2.bootstrap_reachability_matrix(values, 3)
        fit.assert_not_called()

    def test_bad_fitted_matrix_is_not_accepted(self):
        for invalid in (np.eye(2), np.full((3, 3), np.nan)):
            with self.subTest(shape=invalid.shape), patch.object(m2, 'estimate_adjacency_matrix', return_value=invalid):
                with self.assertRaisesRegex(RuntimeError, 'replicate 1/3 failed'):
                    m2.bootstrap_reachability_matrix(np.ones((10, 3)), 3)


class ReliabilityFileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.adjacency = self.base / 'adjacency_matrix_4.csv'
        self.dataset = self.base / 'std_dataset_4.csv'
        self.output = self.base / 'reliability'
        np.savetxt(self.adjacency, GRAPHS[0], delimiter=',')
        pd.DataFrame(np.arange(30).reshape(10, 3), columns=['a', 'b', 'c']).to_csv(self.dataset, index=False)

    def process(self, **kwargs):
        return m2.process_adjacency_matrix(
            self.adjacency, self.output, 4, .01, None, 1, **kwargs,
        )

    def test_missing_data_does_not_fall_back_to_deterministic(self):
        with self.assertRaisesRegex(ValueError, 'requires the corresponding'):
            self.process()
        self.assertFalse(self.output.exists())

    def test_saved_frequency_keeps_precision_id_and_provenance(self):
        with patch.object(m2, 'estimate_adjacency_matrix', side_effect=GRAPHS):
            path = self.process(dataset_path=self.dataset, n_bootstraps=3, random_state=17)
        self.assertEqual(path.name, 'reachprob_5.csv')
        np.testing.assert_allclose(np.loadtxt(path, delimiter=','), EXPECTED, atol=1e-15)
        metadata = json.loads(path.with_suffix('.metadata.json').read_text(encoding='utf-8'))
        self.assertEqual(metadata['method'], 'bootstrap')
        self.assertEqual(metadata['n_bootstraps'], 3)
        self.assertEqual(metadata['columns'], ['a', 'b', 'c'])
        self.assertEqual(metadata['sample_size'], 10)
        self.assertEqual(metadata['random_state'], 17)
        self.assertEqual(metadata['graph_id'], 4)

    def test_fractional_reliability_reaches_ot_mass_with_correct_orientation(self):
        with patch.object(m2, 'estimate_adjacency_matrix', side_effect=GRAPHS):
            self.process(dataset_path=self.dataset, n_bootstraps=3)
        with patch.object(m5, 'REACHABILITY_OUTPUT_OFFSET', 1):
            reliability = m5.load_reachability_matrix(4, self.output)
        diagram = m5.attach_reachability_confidence([[(0, np.inf), (0, 2), 3]], reliability)
        self.assertEqual(diagram[0][3], 1/3)
        prepared = m5.DiagramArrays(diagram, infinity_allow=True)
        np.testing.assert_allclose(prepared.weights, [1])
        # Reverse direction has a separate probability, not a symmetric entry.
        self.assertEqual(m5.get_confidence_from_label((2, 1), reliability), 1/3)
        self.assertEqual(m5.get_confidence_from_label((1, 0), reliability), 1e-12)

    def test_failure_writes_no_reliability_file(self):
        with patch.object(m2, 'estimate_adjacency_matrix', side_effect=ValueError('fit failed')):
            with self.assertRaises(RuntimeError):
                self.process(dataset_path=self.dataset, n_bootstraps=3)
        self.assertFalse(self.output.exists())

    def test_column_count_mismatch_does_not_fit(self):
        pd.DataFrame(np.ones((10, 2))).to_csv(self.dataset, index=False)
        with patch.object(m2, 'estimate_adjacency_matrix') as fit:
            with self.assertRaisesRegex(ValueError, 'column count mismatch'):
                self.process(dataset_path=self.dataset)
        fit.assert_not_called()

    def test_explicit_deterministic_mode_needs_no_dataset_or_fit(self):
        with patch.object(m2, 'estimate_adjacency_matrix') as fit:
            path = self.process(method='deterministic')
        np.testing.assert_array_equal(np.loadtxt(path, delimiter=','), [[1, 1, 1], [0, 1, 1], [0, 0, 1]])
        fit.assert_not_called()
        metadata = json.loads(path.with_suffix('.metadata.json').read_text(encoding='utf-8'))
        self.assertEqual(metadata['n_bootstraps'], 0)

    def test_main_matches_noncontiguous_dataset_ids_and_uses_bootstrap_by_default(self):
        adjacency_dir = self.base / 'adjacency'
        dataset_dir = self.base / 'datasets'
        adjacency_dir.mkdir()
        dataset_dir.mkdir()
        for index in (4, 12):
            np.savetxt(adjacency_dir / f'adjacency_matrix_{index}.csv', GRAPHS[0], delimiter=',')
            pd.DataFrame(np.arange(30).reshape(10, 3)).to_csv(dataset_dir / f'std_dataset_{index}.csv', index=False)
        argv = ['step02', '--input-dir', str(adjacency_dir), '--dataset-dir', str(dataset_dir),
                '--output-dir', str(self.output), '--n-bootstraps', '3', '--n-jobs', '1']
        with patch.object(sys, 'argv', argv), patch.object(m2, 'estimate_adjacency_matrix', side_effect=GRAPHS * 2) as fit:
            with contextlib.redirect_stdout(io.StringIO()):
                m2.main()
        self.assertEqual(fit.call_count, 6)
        for filename in ('reachprob_5.csv', 'reachprob_13.csv'):
            np.testing.assert_allclose(np.loadtxt(self.output / filename, delimiter=','), EXPECTED)

    def test_missing_matching_id_fails_before_any_fit(self):
        argv = ['step02', '--input-dir', str(self.base), '--dataset-dir', str(self.base),
                '--output-dir', str(self.output), '--n-jobs', '1']
        self.dataset.rename(self.base / 'std_dataset_99.csv')
        with patch.object(sys, 'argv', argv), patch.object(m2, 'estimate_adjacency_matrix') as fit:
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(FileNotFoundError, 'graph ID 4'):
                m2.main()
        fit.assert_not_called()


if __name__ == '__main__':
    unittest.main()
