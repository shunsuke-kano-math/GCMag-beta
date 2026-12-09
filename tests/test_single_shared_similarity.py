"""Legacy shared-file layouts and automatic single-CSV selection."""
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
from gcmag_similarity import find_shared_similarity, load_similarity_matrix
import main_causal

SPEC = importlib.util.spec_from_file_location('step05_shared_tests', ROOT / '05_persistence_diagram_to_OT_distance.py')
step = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(step)


class SharedSelectionTests(unittest.TestCase):
    def test_single_csv_any_name_directory_precedence_and_legacy_location(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / 'similarity_matrices'
            legacy = root / 'similarity_matrix.csv'
            self.assertIsNone(find_shared_similarity(directory, legacy))
            pd.DataFrame(np.eye(2)).to_csv(legacy, index=False, header=False)
            self.assertEqual(find_shared_similarity(directory, legacy), legacy)
            directory.mkdir()
            single = directory / 'an arbitrary name.csv'
            single.write_bytes(legacy.read_bytes())
            self.assertEqual(find_shared_similarity(directory, legacy), single)
            (directory / 'similarity_2_7.csv').write_bytes(legacy.read_bytes())
            self.assertIsNone(find_shared_similarity(directory, legacy))

    def test_generated_or_failed_manifest_never_becomes_shared(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame(np.eye(2)).to_csv(root / 'similarity_2_7.csv', index=False, header=False)
            for status in ('complete', 'in_progress'):
                (root / 'manifest.json').write_text(json.dumps({'status': status, 'graph_ids': [2, 7]}))
                self.assertIsNone(find_shared_similarity(root))

    def test_causal_runner_skips_pooling_for_single_or_legacy_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory, legacy = root / 'pairs', root / 'similarity_matrix.csv'
            directory.mkdir()
            for path in (directory / 'shared.csv', legacy):
                pd.DataFrame(np.eye(2)).to_csv(path, header=False, index=False)
                with patch.object(main_causal, 'SIMILARITY_MATRIX_DIR', directory), \
                     patch.object(main_causal, 'SIMILARITY_MATRIX_PATH', legacy), \
                     patch.object(main_causal, 'prepare_causal_similarities_from_cache') as pool, \
                     patch.object(main_causal, 'check_script_exists', return_value=True), \
                     patch.object(main_causal, 'run_command', return_value=(True, 0)) as run, \
                     patch.object(sys, 'argv', ['main_causal.py', '--only', '05']), \
                     contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stopped:
                    main_causal.main()
                self.assertEqual(stopped.exception.code, 0)
                pool.assert_not_called()
                self.assertEqual(run.call_args.args[0], ['05_persistence_diagram_to_OT_distance.py', '--similarity-matrix', str(path)])
                path.unlink()


@unittest.skipUnless(step.POT_AVAILABLE, 'POT required')
class SharedLayoutIntegrationTests(unittest.TestCase):
    def run_layout(self, layout, filename='shared.csv', *, labeled=False):
        matrix = np.array([[1., .2], [.7, 1.]])
        # Sparse unsorted graph IDs make unintended graph-ID transposes visible.
        ids = [7, 2, 11]
        diagrams = [[[(0., 3.), (0, 1), 2.]], [[(.2, 4.), (1, 0), 1.]], [[(.1, 3.5), (0, 0), 1.]]]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / 'intermediate/04_persistence_diagram/latest_persistence_diagram.pkl'
            cache.parent.mkdir(parents=True)
            cache.write_bytes(pickle.dumps({'graphs': [{'graph_id': g} for g in ids], 'pdss': diagrams, 'pdss_all': diagrams}))
            (root / 'first_input').mkdir()
            (root / 'first_input/label.txt').write_text('a\nb\n')
            directory = root / 'first_input/similarity_matrices'
            path = root / 'first_input/similarity_matrix.csv' if layout == 'legacy' else directory / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            if labeled:
                pd.DataFrame(matrix, index=['a', 'b'], columns=['a', 'b']).loc[['b', 'a'], ['a', 'b']].to_csv(path)
            else:
                pd.DataFrame(matrix).to_csv(path, header=False, index=False)
            original = path.read_bytes()
            command = [sys.executable, str(ROOT / '05_persistence_diagram_to_OT_distance.py')]
            if layout == 'explicit_directory':
                command.extend(['--similarity-dir', str(directory)])
            env = dict(os.environ, GCMAG_N_JOBS='1')
            subprocess.run(command, cwd=root, env=env, check=True, capture_output=True, text=True, timeout=90)
            output = root / 'intermediate/05_OT_distance/latest_OT_distance.npy'
            actual = np.load(output)
            enriched = [[[*point, 1.] for point in diagram] for diagram in diagrams]
            for i in range(3):
                for j in range(i + 1, 3):
                    expected = step.OT_distance_with_diag_and_conf_return_plan(enriched[i], enriched[j], matrix)[0]
                    self.assertAlmostEqual(actual[i, j], expected)
            metadata = json.loads(output.with_suffix('.json').read_text())
            self.assertEqual(metadata['similarity_input'], {'mode': 'shared', 'path': str(path.resolve()), 'automatic': True})
            self.assertEqual(path.read_bytes(), original)
            self.assertFalse((root / 'intermediate/05_similarity_matrices').exists())

    def test_pre_pairwise_layout_without_new_command_line_flags(self):
        self.run_layout('legacy', labeled=True)

    def test_single_csv_in_default_directory(self):
        self.run_layout('default_directory', 'correlation matrix.csv')

    def test_single_pair_named_csv_is_shared_for_all_pairs(self):
        self.run_layout('explicit_directory', 'similarity_2_7.csv', labeled=True)


if __name__ == '__main__':
    unittest.main()
