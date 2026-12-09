"""Regression checks for unnormalized persistence-diagram transport.

The reference LP uses only real transport variables and explicit deletion
variables, independently of the augmented balanced-transport implementation.
"""

import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.optimize import linprog


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPEC = importlib.util.spec_from_file_location(
    'step05_ot_tests', ROOT / '05_persistence_diagram_to_OT_distance.py',
)
ot_step = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ot_step)


def point(birth, death, weight=1.0, confidence=1.0, label=(0, 1)):
    return [(birth, death), label, weight, confidence]


def reference_partial_transport(diagram1, diagram2, similarity, label_lambda=1.0):
    """Solve the unnormalized objective without any dummy transport nodes."""
    n, m = len(diagram1), len(diagram2)
    if not n and not m:
        return 0.0
    masses1 = np.array([p[2] * p[3] for p in diagram1])
    masses2 = np.array([p[2] * p[3] for p in diagram2])
    cost = np.zeros((n, m))
    for i, p in enumerate(diagram1):
        for j, q in enumerate(diagram2):
            cost[i, j] = sum((p[0][k] - q[0][k]) ** 2 for k in (0, 1))
            cost[i, j] += label_lambda * sum(
                (-np.log(np.clip(abs(similarity[p[1][k], q[1][k]]), 1e-12, 1))) ** 2
                for k in (0, 1)
            )
    if cost.size:
        floor = max(float(np.median(np.r_[cost.min(axis=1),
                                          cost.min(axis=0)])), 1e-12)
    else:
        floor = 1.0
    deletion1 = [p[3] * max((p[0][1] - p[0][0]) ** 2 / 2, floor)
                 for p in diagram1]
    deletion2 = [p[3] * max((p[0][1] - p[0][0]) ** 2 / 2, floor)
                 for p in diagram2]

    # Variables: real x_ij, unused source masses, unused target masses.
    objective = np.r_[cost.ravel(), deletion1, deletion2]
    constraints = np.zeros((n + m, n * m + n + m))
    for i in range(n):
        constraints[i, i * m:(i + 1) * m] = 1
        constraints[i, n * m + i] = 1
    for j in range(m):
        constraints[n + j, j:n * m:m] = 1
        constraints[n + j, n * m + n + j] = 1
    result = linprog(
        objective, A_eq=constraints, b_eq=np.r_[masses1, masses2],
        bounds=(0, None), method='highs',
    )
    if not result.success:
        raise AssertionError(result.message)
    return max(float(result.fun), 0.0)


class PointMassTests(unittest.TestCase):
    def test_label_lambda_cli_and_validation(self):
        self.assertEqual(ot_step.parse_args([]).label_lambda, 1.0)
        self.assertEqual(ot_step.parse_args(['--label-lambda', '2.5']).label_lambda, 2.5)
        self.assertEqual(ot_step.parse_args(['--lambda', '.25']).label_lambda, .25)
        for invalid in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                ot_step.OT_distance_with_diag_and_conf_return_plan([], [], None, label_lambda=invalid)

    def test_mass_is_base_weight_times_confidence_without_normalization(self):
        diagram = [point(0, 1, 3, .2), point(1, 4, 2, .9)]
        np.testing.assert_allclose(ot_step.calculate_weights(diagram), [.6, 1.8])
        self.assertAlmostEqual(ot_step.calculate_weights(diagram).sum(), 2.4)
        self.assertEqual(ot_step.calculate_weights([]).size, 0)

    def test_original_confidence_factor_in_deletion_unit_cost_is_preserved(self):
        diagram = [point(0, 1, 8, .25), point(1, 5, 3, .9)]
        np.testing.assert_allclose(ot_step.diagonal_costs_sq(diagram, 1, infinity_allow=False), [.25, 7.2])

    def test_original_log_similarity_cost_is_preserved(self):
        similarity = np.array([[1, -.25, 0], [-.25, 1, .5], [0, .5, 1]])
        a = [point(0, 2, label=(0, 1))]
        b = [point(1, 4, label=(1, 2)), point(0, 2, label=(2, 1))]
        expected = [[5 + np.log(.25) ** 2 + np.log(.5) ** 2,
                     np.log(1e-12) ** 2]]
        np.testing.assert_allclose(ot_step.make_cost_matrix_sq(a, b, similarity, infinity_allow=False), expected)


@unittest.skipUnless(ot_step.POT_AVAILABLE, 'POT is required for transport tests')
class UnnormalizedTransportTests(unittest.TestCase):
    def setUp(self):
        self.similarity = np.array([
            [1, -.8, .2, .5], [-.8, 1, .4, -.3],
            [.2, .4, 1, .7], [.5, -.3, .7, 1],
        ])

    def solve(self, a, b):
        return ot_step.OT_distance_with_diag_and_conf_return_plan(a, b, self.similarity, infinity_allow=False)

    def test_label_lambda_matches_independent_partial_lp_and_parallel_outputs(self):
        a = [point(0, 2, 2, .7, (0, 1)), point(.2, 3, 1, .4, (1, 2))]
        b = [point(.1, 2.5, 1.5, .8, (2, 3))]
        for multiplier in (.25, 4.0):
            expected = reference_partial_transport(a, b, self.similarity, multiplier)
            actual = ot_step.OT_distance_with_diag_and_conf_return_plan(
                a, b, self.similarity, infinity_allow=False, label_lambda=multiplier)[0]
            self.assertAlmostEqual(actual ** 2, expected, places=8)
            # Exponentiated coordinates must scale the label term in the same way.
            p, q = [point(0, 1, label=(0, 1))], [point(.5, 2, label=(2, 3))]
            for mode in (False, True):
                base = ot_step.make_cost_matrix_sq(p, q, self.similarity, infinity_allow=mode)
                scaled = ot_step.make_cost_matrix_sq(
                    p, q, self.similarity, infinity_allow=mode, label_lambda=multiplier)
                label_term = sum((-np.log(abs(self.similarity[u, v]))) ** 2
                                 for u, v in zip((0, 1), (2, 3)))
                np.testing.assert_allclose(scaled - base, (multiplier - 1) * label_term)
            with tempfile.TemporaryDirectory() as directory:
                directory = Path(directory)
                for jobs in (1, 2):
                    with contextlib.redirect_stdout(io.StringIO()):
                        matrix = ot_step.compute_OT_distance_and_save_rankings(
                            [a, b, []], self.similarity, directory / 'D.npy',
                            directory / 'rankings.csv', directory / 'pairs.csv',
                            n_jobs=jobs, infinity_allow=False, label_lambda=multiplier)
                    self.assertAlmostEqual(matrix[0, 1] ** 2, expected, places=8)
                    self.assertEqual(json.loads((directory / 'D.json').read_text())['label_lambda'], multiplier)
                with contextlib.redirect_stdout(io.StringIO()):
                    latest, dated = ot_step.save_latest_and_timestamped_distance(
                        matrix, directory, label_lambda=multiplier)
                for path in (latest, dated):
                    self.assertEqual(json.loads(Path(path).with_suffix('.json').read_text())['label_lambda'], multiplier)

    def test_empty_diagrams_use_the_same_unnormalized_objective(self):
        self.assertEqual(self.solve([], [])[0], 0)
        diagram = [point(0, 1, 2, .5), point(0, 4, 3, .25)]
        # Masses 1 and 3/4, deletion unit costs 1/2 and 2.
        for a, b in ((diagram, []), ([], diagram)):
            result = self.solve(a, b)
            self.assertAlmostEqual(result[0], np.sqrt(2))
            self.assertEqual(result[1:], (None, None, None, None, None))

    def test_confidence_is_kept_in_mass_and_deletion_cost_against_empty(self):
        full = self.solve([point(0, 1, 8, 1)], [])[0]
        quarter = self.solve([point(0, 1, 8, .25)], [])[0]
        self.assertAlmostEqual(full, np.sqrt(8))
        self.assertAlmostEqual(quarter, np.sqrt(.5))
        # Squared deletion cost contains q**2, exactly as requested.
        self.assertAlmostEqual(quarter / full, .25)

    def test_confidence_is_kept_in_mass_and_deletion_cost_between_nonempty(self):
        full = self.solve([point(0, 2, 8, 1)], [point(0, 2, 4, 1)])[0]
        quarter = self.solve([point(0, 2, 8, .25)], [point(0, 2, 4, .25)])[0]
        self.assertAlmostEqual(full, np.sqrt(8))
        self.assertAlmostEqual(quarter, np.sqrt(.5))
        self.assertAlmostEqual(quarter / full, .25)

    def test_same_locations_with_unequal_mass_require_deletion(self):
        a, b = [point(0, 2, 3)], [point(0, 2, 1)]
        result = self.solve(a, b)
        self.assertAlmostEqual(result[0], 2)
        self.assertAlmostEqual(result[1][0, 0], 1)
        self.assertAlmostEqual(self.solve(b, a)[0], 2)

    def test_nonempty_objective_is_not_divided_by_two(self):
        a, b = [point(0, 2, 3)], [point(.5, 2.5, 3)]
        distance, plan, _, cost, *_ = self.solve(a, b)
        self.assertAlmostEqual(distance ** 2, 1.5)
        self.assertAlmostEqual(distance ** 2, float(np.sum(plan * cost)))

    def test_mass_scaling_has_square_root_homogeneity(self):
        a = [point(-1, 1, 2, .7), point(0, 3, .4, .3, (1, 2))]
        b = [point(.2, 2, 1.7, .8)]
        for factor in (.04, 7):
            scaled_a = [[p[0], p[1], p[2] * factor, p[3]] for p in a]
            scaled_b = [[p[0], p[1], p[2] * factor, p[3]] for p in b]
            self.assertAlmostEqual(self.solve(scaled_a, scaled_b)[0],
                                   np.sqrt(factor) * self.solve(a, b)[0])
            self.assertAlmostEqual(self.solve(scaled_a, [])[0],
                                   np.sqrt(factor) * self.solve(a, [])[0])

    def test_augmented_transport_matches_direct_partial_transport_lp(self):
        rng = np.random.default_rng(20261014)
        for case in range(80):
            diagrams = []
            for size in rng.integers(0, 4, size=2):
                diagram = []
                for _ in range(size):
                    birth = rng.uniform(-1, 1)
                    labels = tuple(rng.choice(4, size=2, replace=False))
                    diagram.append(point(
                        birth, birth + rng.uniform(.05, 3),
                        rng.uniform(.1, 3), rng.uniform(.05, 1), labels,
                    ))
                diagrams.append(diagram)
            a, b = diagrams
            with self.subTest(case=case, sizes=(len(a), len(b))):
                expected = reference_partial_transport(a, b, self.similarity)
                distance, plan, _, cost, source, target = self.solve(a, b)
                self.assertAlmostEqual(distance ** 2, expected, places=8)
                self.assertAlmostEqual(self.solve(b, a)[0], distance, places=8)
                if plan is not None:
                    np.testing.assert_allclose(plan.sum(axis=1), source, atol=1e-9)
                    np.testing.assert_allclose(plan.sum(axis=0), target, atol=1e-9)
                    self.assertAlmostEqual(float(np.sum(plan * cost)), expected, places=8)

    def test_rankings_and_saved_matrix_use_actual_transport_mass(self):
        a, b = [point(0, 2, 3)], [point(.5, 2.5, 1)]
        distance, plan, cross_cost, full_cost, *_ = self.solve(a, b)
        rows = ot_step.topk_real_match_rows(0, 1, a, b, plan, cross_cost, full_cost,
                                          k=10, gamma_threshold=0)
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]['gamma'], 1)
        self.assertAlmostEqual(rows[0]['contrib_sq'], .5)
        self.assertAlmostEqual(rows[0]['share_real'], 1)
        self.assertAlmostEqual(rows[0]['share_total'], .5 / distance ** 2)
        self.assertAlmostEqual(distance ** 2, 4.5)

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                matrix = ot_step.compute_OT_distance_and_save_rankings(
                    [a, b, []], self.similarity,
                    directory / 'distances.npy', directory / 'rankings.csv',
                    directory / 'pairs.csv', infinity_allow=False,
                )
            self.assertAlmostEqual(matrix[0, 1], distance)
            self.assertAlmostEqual(matrix[0, 2], np.sqrt(6))
            np.testing.assert_allclose(matrix, matrix.T)
            np.testing.assert_array_equal(matrix.diagonal(), 0)
            np.testing.assert_allclose(np.load(directory / 'distances.npy'), matrix)
            with (directory / 'pairs.csv').open(newline='', encoding='utf-8') as file:
                self.assertEqual(len(list(csv.DictReader(file))), 3)


if __name__ == '__main__':
    unittest.main()
