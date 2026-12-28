import unittest

import numpy as np
import pandas as pd

from conformal_groups import delay_band, grouped_cqr
from validate_intervals import METHODS, metrics, summarize


class TestExperiments(unittest.TestCase):
    def test_groups_and_fallback(self):
        np.testing.assert_array_equal(delay_band([60, 61, 300, 301]), [0, 1, 1, 2])
        lo, hi, audit = grouped_cqr(
            [60] * 10 + [301] * 10, np.r_[1:11, 11:21], np.zeros(20), np.zeros(20),
            [60, 300, 301], [0] * 3, [0] * 3, [-15] * 3, [15] * 3, 90, min_rows=10)
        np.testing.assert_array_equal(hi, [10, 15, 20])
        np.testing.assert_array_equal(lo, -hi)
        self.assertTrue(audit[1]["pooled_fallback"])

    def test_score(self):
        result = metrics(np.array([-2, 0, 1, 3]), np.zeros(4), np.ones(4), 90)
        np.testing.assert_array_equal(result["score_sec"], [41, 1, 1, 41])
        np.testing.assert_array_equal(result["coverage"], [0, 1, 1, 0])

    def test_bootstrap(self):
        df = pd.DataFrame(dict(service_date=["01JAN2025"] * 2 + ["02JAN2025"],
                               y_delta_sec=[0, 0, 2], y_pred=[0, 0, 0]))
        for method in METHODS:
            df[f"{method}_lower_90"] = -1
            df[f"{method}_upper_90"] = 1
        rows = list(summarize(df, 90, "day", 100, 1))
        self.assertEqual(rows[0]["blocks"], 2)
        self.assertAlmostEqual(rows[0]["estimate"], 2 / 3)
        self.assertTrue(all(r["diff_low95"] == r["diff_high95"] == 0 for r in rows))
        one = next(summarize(df, 90, "week", 100, 1))
        self.assertTrue(np.isnan(one["low95"]))
