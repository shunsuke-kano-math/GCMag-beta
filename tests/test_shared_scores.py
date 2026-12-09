import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcmag_shared_scores import MATCH_COLUMNS, shared_rankings


class TestSharedRankings(unittest.TestCase):
    def test_zero_contributions_competing_groups_and_noise(self):
        matches = pd.DataFrame([
            (0, 1, 0, 1, 0, 1, 0.6, 0.0),
            (0, 1, 0, 1, 0, 1, 0.3, 2.0),
            (3, 4, 0, 1, 0, 1, 0.2, 0.0),
            (1, 5, 0, 1, 0, 1, 0.9, 4.0),
        ], columns=MATCH_COLUMNS)
        tau, ranks = shared_rankings(matches, [0, 0, 0, 1, 1, -1])
        self.assertEqual(tau, 4)
        ranks = ranks.set_index("group")
        mean = (0.6 + 0.3 * np.exp(-0.5)) / 3
        self.assertEqual(ranks.loc["K1", "pair_count"], 3)
        self.assertAlmostEqual(ranks.loc["K1", "mean_score"], mean)
        self.assertAlmostEqual(ranks.loc["K1", "excess"], mean - 0.2)

    def test_no_transport_and_zero_costs(self):
        matches = pd.DataFrame(columns=MATCH_COLUMNS)
        tau, ranks = shared_rankings(matches, [0, 0])
        self.assertEqual(tau, 1)
        self.assertTrue(ranks.empty)
        matches.loc[0] = (0, 1, 0, 1, 0, 1, 1, 0)
        _, ranks = shared_rankings(matches, [0, 0])
        self.assertEqual(ranks.mean_score.iloc[0], 1)
        self.assertTrue(np.isnan(ranks.excess.iloc[0]))
        with self.assertRaises(ValueError):
            shared_rankings(matches, [0, 0], tau=0)
