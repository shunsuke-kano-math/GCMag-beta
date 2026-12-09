"""Pair input, causal pooling, and end-to-end OT regressions."""

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gcmag_similarity import (
    PairwiseSimilarities, load_similarity_matrix, pooled_correlation,
    prepare_causal_similarities, prepare_causal_similarities_from_cache,
)
import main_causal
import main as main_core

SPEC = importlib.util.spec_from_file_location('step05_pair_tests', ROOT / '05_persistence_diagram_to_OT_distance.py')
ot_step = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ot_step)


def write_matrix(path, matrix):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(matrix).to_csv(path, header=False, index=False)


class PairInputTests(unittest.TestCase):
    def test_ids_reverse_orientation_and_labeled_axis_alignment(self):
        matrix = np.array([[1, .2], [.7, 1]])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Rows/columns in the file are deliberately in different orders.
            pd.DataFrame(matrix, index=['a', 'b'], columns=['a', 'b']).loc[
                ['b', 'a'], ['a', 'b']].to_csv(root / 'similarity_7_2.csv')
            provider = PairwiseSimilarities([7, 2], directory=root, labels=['a', 'b'])
            np.testing.assert_allclose(provider.matrix(0, 1), matrix)
            np.testing.assert_allclose(provider.matrix(1, 0), matrix.T)
            mapping = PairwiseSimilarities([7, 2], matrices={(2, 7): matrix.T})
            np.testing.assert_allclose(mapping.matrix(0, 1), matrix)
            write_matrix(root / 'similarity_2_7.csv', matrix)
            with self.assertRaisesRegex(ValueError, 'one orientation'):
                PairwiseSimilarities([2, 7], directory=root)

    def test_missing_invalid_and_mismatched_matrices_fail_before_transport(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                PairwiseSimilarities([2, 7], directory=root)
            for bad in ([[1, 2], [0, 1]], [[1, np.nan], [0, 1]], [[1, 0, 0], [0, 1, 0]]):
                write_matrix(root / 'similarity_2_7.csv', bad)
                with self.assertRaises(ValueError):
                    PairwiseSimilarities([2, 7], directory=root)
            write_matrix(root / 'similarity_2_7.csv', np.eye(2))
            write_matrix(root / 'similarity_2_11.csv', np.eye(3))
            with self.assertRaisesRegex(ValueError, 'same vertex set'):
                PairwiseSimilarities([2, 7, 11], directory=root)

    def test_labeled_and_headerless_csvs(self):
        matrix = np.array([[1, -.6], [-.6, 1]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'matrix.csv'
            write_matrix(path, matrix)
            np.testing.assert_allclose(load_similarity_matrix(path, ['a', 'b']), matrix)
            for labels in (['a', 'b'], ['0', '1']):
                pd.DataFrame(matrix, index=labels, columns=labels).to_csv(path)
                np.testing.assert_allclose(load_similarity_matrix(path, labels), matrix)
                np.testing.assert_allclose(load_similarity_matrix(path), matrix)
            with self.assertRaisesRegex(ValueError, 'labels do not match'):
                load_similarity_matrix(path, ['x', 'y'])

    def test_cli_directory(self):
        self.assertEqual(ot_step.parse_args(['--similarity-dir', 'pairs']).similarity_dir, 'pairs')

    def test_shared_cli_and_mutually_exclusive_inputs(self):
        self.assertEqual(ot_step.parse_args(['--similarity-matrix', 'shared.csv']).similarity_matrix, 'shared.csv')
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stopped:
            ot_step.parse_args(['--similarity-matrix', 'shared.csv', '--similarity-dir', 'pairs'])
        self.assertEqual(stopped.exception.code, 2)

    def test_both_runners_forward_shared_input_only_to_step05(self):
        for runner in (main_core, main_causal):
            with self.subTest(runner=runner.__name__), \
                 patch.object(main_causal, 'prepare_causal_similarities_from_cache') as prepare, \
                 patch.object(runner, 'check_script_exists', return_value=True), \
                 patch.object(runner, 'run_command', return_value=(True, 0)) as run, \
                 patch.object(sys, 'argv', ['runner', '--only', '04', '05', '--similarity-matrix', 'a shared.csv']), \
                 contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stopped:
                runner.main()
            self.assertEqual(stopped.exception.code, 0)
            prepare.assert_not_called()
            self.assertEqual(run.call_args_list[0].args, (['04_simplex_tree_to_persistence_diagram.py'], '04'))
            self.assertEqual(run.call_args_list[1].args, (['05_persistence_diagram_to_OT_distance.py', '--similarity-matrix', 'a shared.csv'], '05'))


class CausalPoolingTests(unittest.TestCase):
    def setUp(self):
        self.first = pd.DataFrame({'a': [0., 1., 2.], 'b': [2., 0., 1.]})
        self.second = pd.DataFrame({'a': [5., 6., 9., 7.], 'b': [4., 8., 5., 6.]})

    def test_vertical_pool_unequal_sample_counts_and_between_dataset_means(self):
        expected = np.corrcoef(np.concatenate([self.first.values, self.second.values]), rowvar=False)
        np.testing.assert_allclose(pooled_correlation(self.first, self.second), expected)
        averaged = (self.first.corr().values + self.second.corr().values) / 2
        self.assertGreater(abs(expected[0, 1] - averaged[0, 1]), .2)

    def test_column_order_and_undefined_correlation_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'same names and order'):
            pooled_correlation(self.first, self.second[['b', 'a']])
        constant = pd.DataFrame({'a': [1., 1.], 'b': [2., 3.]})
        with self.assertRaisesRegex(ValueError, 'constant columns'):
            pooled_correlation(constant, constant)

    def test_manual_override_missing_pairs_and_regeneration_from_current_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            datasets, manual, output = root / 'datasets', root / 'manual', root / 'resolved'
            datasets.mkdir()
            for gid, frame in ((2, self.first), (7, self.second), (11, self.first * 3)):
                frame.to_csv(datasets / f'std_dataset_{gid}.csv', index=False)
            custom = np.array([[1., .2], [.7, 1.]])
            write_matrix(manual / 'similarity_7_2.csv', custom)
            graphs = [{'graph_id': gid} for gid in (7, 2, 11)]
            prepare_causal_similarities(graphs, datasets, manual, output, ['a', 'b'])
            provider = PairwiseSimilarities([7, 2, 11], directory=output)
            np.testing.assert_allclose(provider.matrix(0, 1), custom)
            np.testing.assert_allclose(provider.matrix(1, 2), pooled_correlation(self.first, self.first * 3))
            manifest = json.loads((output / 'manifest.json').read_text())
            self.assertEqual([p['kind'] for p in manifest['pairs']], ['manual', 'pooled_pearson', 'pooled_pearson'])
            self.assertEqual(manifest['pairs'][2]['sample_counts'], [4, 3])
            # Neither the manual input nor an old generated pair may be replaced/reused incorrectly.
            self.second.to_csv(datasets / 'std_dataset_11.csv', index=False)
            prepare_causal_similarities(graphs, datasets, manual, output, ['a', 'b'])
            np.testing.assert_allclose(provider.matrix(1, 2), pooled_correlation(self.first, self.second))
            np.testing.assert_allclose(load_similarity_matrix(manual / 'similarity_7_2.csv'), custom)

    def test_all_manual_pairs_need_no_datasets_and_failed_run_is_unusable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_matrix(root / 'manual/similarity_2_7.csv', np.eye(2))
            graphs = [{'graph_id': 2}, {'graph_id': 7}]
            prepare_causal_similarities(graphs, root / 'missing', root / 'manual', root / 'out')
            PairwiseSimilarities([7, 2], directory=root / 'out')
            with self.assertRaisesRegex(ValueError, 'stale'):
                PairwiseSimilarities([2, 11], directory=root / 'out')
            with self.assertRaises(FileNotFoundError):
                prepare_causal_similarities(graphs + [{'graph_id': 11}], root / 'missing', root / 'manual', root / 'out')
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                PairwiseSimilarities([2, 7, 11], directory=root / 'out')

    def test_cache_graph_ids_and_wrapper_step05(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / 'cache.pkl'
            cache.write_bytes(pickle.dumps({'graphs': [{'graph_id': 2}, {'graph_id': 7}], 'pdss': [[], []], 'pdss_all': [[], []]}))
            write_matrix(root / 'manual/similarity_2_7.csv', np.eye(2))
            result = prepare_causal_similarities_from_cache(cache, root / 'missing', root / 'manual', root / 'out', root / 'label.txt')
            with patch.object(main_causal, 'prepare_causal_similarities_from_cache', return_value=result) as prepare, \
                 patch.object(main_causal, 'check_script_exists', return_value=True), \
                 patch.object(main_causal, 'run_command', return_value=(True, 0)) as run, \
                 patch.object(sys, 'argv', ['main_causal.py', '--only', '05']), \
                 contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stopped:
                main_causal.main()
            self.assertEqual(stopped.exception.code, 0)
            prepare.assert_called_once()
            self.assertEqual(run.call_args.args, (['05_persistence_diagram_to_OT_distance.py', '--similarity-dir', str(result)], '05'))
            self.assertEqual(main_causal.PIPELINE_STEPS['03'][-2:], ['neglogabs', '--transpose-adjacency-matrix'])


@unittest.skipUnless(ot_step.POT_AVAILABLE, 'POT required')
class PairwiseOTTests(unittest.TestCase):
    def test_shared_csv_command_matches_api_and_records_input(self):
        matrix = np.array([[1., -.6], [-.6, 1.]])
        diagrams = [[[(0., 3.), (0, 1), 2.]], [[(.2, 4.), (1, 0), 1.]], []]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / 'intermediate/04_persistence_diagram/latest_persistence_diagram.pkl'
            cache.parent.mkdir(parents=True)
            cache.write_bytes(pickle.dumps({'graphs': [{'graph_id': g} for g in (2, 7, 11)], 'pdss': diagrams, 'pdss_all': diagrams}))
            (root / 'first_input').mkdir()
            (root / 'first_input/label.txt').write_text('a\nb\n', encoding='utf-8')
            path = root / 'shared matrix.csv'
            pd.DataFrame(matrix, index=['a', 'b'], columns=['a', 'b']).loc[['b', 'a'], ['b', 'a']].to_csv(path)
            # No pair directory and no datasets: the explicit shared file suffices.
            env = dict(os.environ, PYTHONUTF8='1', GCMAG_N_JOBS='1')
            subprocess.run([sys.executable, str(ROOT / '05_persistence_diagram_to_OT_distance.py'),
                            '--similarity-matrix', str(path), '--label-lambda', '2.5'],
                           cwd=root, env=env, check=True, capture_output=True, text=True, timeout=90)
            output = root / 'intermediate/05_OT_distance/latest_OT_distance.npy'
            actual = np.load(output)
            enriched = [[[*point, 1.] for point in diagram] for diagram in diagrams]
            for i in range(3):
                for j in range(i + 1, 3):
                    expected = ot_step.OT_distance_with_diag_and_conf_return_plan(
                        enriched[i], enriched[j], matrix, label_lambda=2.5)[0]
                    self.assertAlmostEqual(actual[i, j], expected)
            meta = json.loads(output.with_suffix('.json').read_text())
            self.assertEqual(meta['similarity_input'], {'mode': 'shared', 'path': str(path.resolve())})
            self.assertEqual(meta['label_lambda'], 2.5)

    def test_distinct_pair_costs_sparse_ids_parallel_and_both_coordinate_modes(self):
        diagrams = [
            [[(0., 3.), (0, 1), 2., .8]],
            [[(.2, 4.), (1, 0), 1., .9]],
            [[(.3, float('inf')), (1, 0), 1., 1.], [(0., 3.), (1, 0), 2., .8]],
            [],
        ]
        ids = [7, 2, 11, 19]
        matrices = {(2, 7): [[1, .2], [.7, 1]], (7, 11): [[1, .9], [.8, 1]],
                    (2, 11): [[1, -.4], [-.3, 1]], (2, 19): np.eye(2),
                    (7, 19): np.eye(2), (11, 19): np.eye(2)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for (a, b), matrix in matrices.items():
                write_matrix(root / f'similarity_{a}_{b}.csv', matrix)
            provider = PairwiseSimilarities(ids, directory=root)
            for infinity in (False, True):
                expected = np.zeros((4, 4))
                for i in range(4):
                    for j in range(i + 1, 4):
                        expected[i, j] = expected[j, i] = ot_step.OT_distance_with_diag_and_conf_return_plan(
                            diagrams[i], diagrams[j], provider.matrix(i, j), infinity_allow=infinity, label_lambda=2.5)[0]
                for jobs in (1, 2):
                    with contextlib.redirect_stdout(io.StringIO()):
                        actual = ot_step.compute_OT_distance_and_save_rankings(
                            diagrams, provider, output_npy=root / 'result.npy',
                            output_rankings_csv=root / 'rankings.csv', output_distances_csv=root / 'pairs.csv',
                            n_jobs=jobs, infinity_allow=infinity, label_lambda=2.5)
                    np.testing.assert_allclose(actual, expected)
                    meta = json.loads((root / 'result.json').read_text())
                    self.assertEqual(meta['similarity_input']['graph_ids'], ids)
                    self.assertEqual(meta['label_lambda'], 2.5)


if __name__ == '__main__':
    unittest.main()
