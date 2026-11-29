"""Tests for cv_splitter.py: the purge and embargo must really prevent leakage.

Run from the repo root:  python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cv_splitter import PurgedWalkForwardSplit, build_forward_return_labels  # noqa: E402

HORIZON = 10
EMBARGO = 10
N_SPLITS = 5


def make_dates(n_days=600, n_tickers=4):
    days = pd.bdate_range("2020-01-01", periods=n_days)
    return pd.Series(np.repeat(days.values, n_tickers)), days


class PurgedSplitter(unittest.TestCase):
    def setUp(self):
        self.dates, self.days = make_dates()
        self.pos = {d: i for i, d in enumerate(self.days.values)}
        self.splitter = PurgedWalkForwardSplit(n_splits=N_SPLITS, label_horizon_days=HORIZON, embargo_days=EMBARGO)
        self.folds = list(self.splitter.split(self.dates))

    def positions(self, idx):
        return sorted({self.pos[d] for d in self.dates.iloc[idx].values})

    def test_produces_folds_and_no_row_overlap(self):
        self.assertGreaterEqual(len(self.folds), 3)
        for train_idx, test_idx in self.folds:
            self.assertEqual(len(set(train_idx) & set(test_idx)), 0)

    def test_training_is_strictly_before_testing(self):
        for train_idx, test_idx in self.folds:
            self.assertLess(max(self.positions(train_idx)), min(self.positions(test_idx)))

    def test_purge_label_windows_do_not_reach_the_test_period(self):
        # A training sample at day t has a label that ends at day t + HORIZON.
        for train_idx, test_idx in self.folds:
            last_train_day = max(self.positions(train_idx))
            first_test_day = min(self.positions(test_idx))
            self.assertLess(last_train_day + HORIZON, first_test_day)

    def test_embargo_after_earlier_test_folds(self):
        test_ranges = []
        for _, test_idx in self.folds:
            p = self.positions(test_idx)
            test_ranges.append((min(p), max(p)))
        for i, (train_idx, _) in enumerate(self.folds):
            train_days = set(self.positions(train_idx))
            for prev_start, prev_end in test_ranges[:i]:
                embargoed = set(range(prev_end + 1, prev_end + 1 + EMBARGO))
                self.assertEqual(train_days & embargoed, set())

    def test_folds_move_forward_in_time(self):
        starts = [min(self.positions(test_idx)) for _, test_idx in self.folds]
        self.assertEqual(starts, sorted(starts))

    def test_too_little_data_is_rejected(self):
        dates, _ = make_dates(n_days=5)
        with self.assertRaises(ValueError):
            list(self.splitter.split(dates))


class Labels(unittest.TestCase):
    def test_forward_return_and_rank(self):
        days = pd.bdate_range("2021-01-01", periods=30)
        rows = []
        for t, growth in (("UP", 1.01), ("FLAT", 1.0), ("DOWN", 0.99)):
            for i, d in enumerate(days):
                rows.append({"date": d, "ticker": t, "close": 100 * growth ** i})
        out = build_forward_return_labels(pd.DataFrame(rows), horizon_days=10)

        up = out[(out.ticker == "UP")].sort_values("date").iloc[0]
        self.assertAlmostEqual(up.actual_forward_return, 1.01 ** 10 - 1, places=9)
        first_day = out[out.date == days[0]].set_index("ticker")["label_rank"]
        self.assertGreater(first_day["UP"], first_day["FLAT"])
        self.assertGreater(first_day["FLAT"], first_day["DOWN"])
        self.assertTrue(((first_day > 0) & (first_day <= 1)).all())
        # the last 10 days of each ticker have no future price, so no label
        self.assertTrue(out[out.date == days[-1]]["actual_forward_return"].isna().all())


if __name__ == "__main__":
    unittest.main()
