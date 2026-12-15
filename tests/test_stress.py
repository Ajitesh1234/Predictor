"""Tests for research/stress_test.py. Synthetic data, no network."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
import stress_test as st  # noqa: E402

DAYS = pd.bdate_range("2020-02-03", periods=25)
DAILY = pd.DataFrame({"A": 0.01, "B": -0.02}, index=DAYS)


def picks(date, a, b):
    return pd.Timestamp(date), pd.Series({"A": a, "B": b})


class StressTest(unittest.TestCase):
    def test_picks_earn_from_the_next_day_only(self):
        out = st.daily_book(dict([picks(DAYS[5], 1.0, 0.0)]), DAILY, cost_bps=0)
        self.assertEqual(out.index[0], DAYS[6])
        self.assertEqual(len(out), 10)
        np.testing.assert_allclose(out, 0.01)

    def test_cost_is_charged_once_when_the_picks_change(self):
        books = dict([picks(DAYS[0], 1.0, 0.0), picks(DAYS[10], 0.0, 1.0)])
        out = st.daily_book(books, DAILY, cost_bps=100)
        self.assertAlmostEqual(out[DAYS[1]], 0.01 - 0.01)
        self.assertAlmostEqual(out[DAYS[2]], 0.01)
        self.assertAlmostEqual(out[DAYS[11]], -0.02 - 0.02)

    def test_window_return_and_worst_fall(self):
        r = pd.Series([0.10, -0.50, 0.10], index=DAYS[:3])
        total, worst = st.window_stats(r, DAYS[0] - pd.Timedelta(days=1), DAYS[2])
        self.assertAlmostEqual(total, 1.1 * 0.5 * 1.1 - 1)
        self.assertAlmostEqual(worst, -0.50)

    def test_a_window_the_data_does_not_cover_gives_nothing(self):
        r = pd.Series(0.01, index=DAYS)
        self.assertIsNone(st.window_stats(r, pd.Timestamp("2018-09-20"), pd.Timestamp("2018-12-24")))


if __name__ == "__main__":
    unittest.main()
