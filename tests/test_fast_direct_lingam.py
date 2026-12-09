"""Numerical parity and integration checks for the accelerated causal wrapper."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gcmag_causal import build_direct_lingam_model, estimate_adjacency_matrix

AVAILABLE = importlib.util.find_spec('lingam') is not None and importlib.util.find_spec('numba') is not None


def dataset(seed=40, n=500, d=5):
    rng = np.random.default_rng(seed)
    coefficients = np.tril(rng.uniform(.2, .8, (d, d)), -1)
    coefficients *= rng.choice([-1, 1], (d, d))
    coefficients[rng.random((d, d)) < .4] = 0
    values = np.linalg.solve(np.eye(d) - coefficients, rng.laplace(size=(n, d)).T).T
    return values[:, rng.permutation(d)]


@unittest.skipUnless(AVAILABLE, 'lingam and numba required')
class FastDirectLiNGAMTests(unittest.TestCase):
    def compare(self, values, **kwargs):
        from lingam import DirectLiNGAM
        from gcmag_fast_lingam import FastDirectLiNGAM
        reference = DirectLiNGAM(random_state=40, **kwargs).fit(values)
        fast = FastDirectLiNGAM(random_state=40, **kwargs).fit(values)
        self.assertEqual(list(reference.causal_order_), list(fast.causal_order_))
        np.testing.assert_allclose(fast.adjacency_matrix_, reference.adjacency_matrix_, rtol=1e-10, atol=1e-10)
        np.testing.assert_array_equal(fast.adjacency_matrix_ != 0, reference.adjacency_matrix_ != 0)
        return fast

    def test_permuted_dags_non_gaussian_noise_scales_and_offsets(self):
        for seed in (1, 17, 40, 73):
            values = dataset(seed)
            for scale in (np.ones(5), np.array([.01, 100., 3., .2, 7.])):
                with self.subTest(seed=seed, scale=scale):
                    self.compare(values * scale + np.arange(5) * 12.)

    def test_direction_is_target_source_and_signed_coefficients_are_preserved(self):
        rng = np.random.default_rng(40)
        parent = rng.laplace(size=2000)
        child = -1.7 * parent + rng.laplace(size=2000)
        fast = self.compare(np.column_stack([parent, child]))
        self.assertLess(fast.adjacency_matrix_[1, 0], -1.)
        self.assertEqual(fast.adjacency_matrix_[0, 1], 0.)

    def test_single_variable_and_two_variables(self):
        for d in (1, 2):
            self.compare(dataset(d=d))

    def test_float32_model_inputs_keep_reference_reduction_semantics(self):
        self.compare(dataset().astype(np.float32))

    def test_hard_and_soft_prior_knowledge_use_reference_semantics(self):
        prior = np.full((5, 5), -1)
        prior[0, 1] = 0
        for soft in (False, True):
            self.compare(dataset(), prior_knowledge=prior, apply_prior_knowledge_softly=soft)

    def test_near_ties_and_nonfinite_scores_defer_to_reference(self):
        from lingam import DirectLiNGAM
        from gcmag_fast_lingam import FastDirectLiNGAM
        values, active = dataset(), np.arange(5)
        for scores in (np.zeros(5), np.full(5, np.nan), np.array([0., 1e-14, 1., 2., 3.])):
            with patch('gcmag_fast_lingam._pairwise_scores', return_value=scores), \
                 patch.object(DirectLiNGAM, '_search_causal_order', return_value=3) as fallback:
                self.assertEqual(FastDirectLiNGAM()._search_causal_order(values, active), 3)
                fallback.assert_called_once()

    def test_degenerate_columns_use_reference_search(self):
        from lingam import DirectLiNGAM
        from gcmag_fast_lingam import FastDirectLiNGAM
        with patch.object(DirectLiNGAM, '_search_causal_order', return_value=1) as fallback:
            self.assertEqual(FastDirectLiNGAM()._search_causal_order(np.ones((10, 2)), np.arange(2)), 1)
            fallback.assert_called_once()

    def test_factory_selection_and_invalid_backend(self):
        from lingam import DirectLiNGAM
        from gcmag_fast_lingam import FastDirectLiNGAM
        self.assertIsInstance(build_direct_lingam_model(17, backend='fast'), FastDirectLiNGAM)
        self.assertIs(type(build_direct_lingam_model(17, backend='reference')), DirectLiNGAM)
        with self.assertRaisesRegex(ValueError, 'Unknown DirectLiNGAM backend'):
            build_direct_lingam_model(backend='misspelled')
        np.testing.assert_allclose(
            estimate_adjacency_matrix(dataset(), backend='fast'),
            estimate_adjacency_matrix(dataset(), backend='reference'), atol=1e-10,
        )

    def test_iid_bootstrap_reachability_parity_including_indirect_paths(self):
        spec = importlib.util.spec_from_file_location('step02_fast_tests', ROOT / '02_adjacency_matrix_to_reachability_matrix.py')
        step = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(step)
        results = []
        for backend in ('reference', 'fast'):
            def fit(values, random_state, selected=backend):
                return estimate_adjacency_matrix(values, random_state, backend=selected)
            with patch.object(step, 'estimate_adjacency_matrix', side_effect=fit):
                results.append(step.bootstrap_reachability_matrix(dataset(), n_bootstraps=8, random_state=73))
        np.testing.assert_array_equal(*results)


if __name__ == '__main__':
    unittest.main()
