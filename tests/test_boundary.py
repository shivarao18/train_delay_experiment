import unittest

import numpy as np
import pandas as pd

from prepare_data import purge_unavailable


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.cut = pd.Timestamp("2024-10-17 07:53:56")
        self.frame = pd.DataFrame(dict(
            snapshot_ts=self.cut - pd.Timedelta(seconds=60),
            last_known_delay_sec=40, planned_horizon_sec=[20, 20, 20, -5],
            y_delta_sec=[-1.00001, -0.00001, 1, 20], horizon_step=[1, 2, 3, 4]))

    def test_cutoff_is_exclusive(self):
        kept, audit = purge_unavailable(self.frame, self.cut)
        self.assertEqual(kept.horizon_step.tolist(), [1, 4])
        self.assertEqual(audit["removed"], 2)
        self.assertLess(audit["latest_retained"], self.cut)

    def test_missing_time(self):
        self.frame.loc[1, "y_delta_sec"] = np.nan
        with self.assertRaises(ValueError):
            purge_unavailable(self.frame, self.cut)
