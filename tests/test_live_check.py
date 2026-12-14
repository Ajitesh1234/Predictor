"""Tests for research/live_check.py. Synthetic prices and a stand-in model, no network."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
import live_check as lc  # noqa: E402


class Model:
    def predict(self, x):
        return x.iloc[:, 0].to_numpy()


def prices(days=420, n=30):
    rng = np.random.default_rng(0)
    dates = pd.bdate_range(end="2026-12-10", periods=days)
    names = ["SPY"] + [f"T{i:02d}" for i in range(n)]
    close = 100 * np.exp(rng.normal(0, 0.02, (days, len(names))).cumsum(axis=0))
    return pd.DataFrame({"date": np.repeat(dates, len(names)), "ticker": names * days,
                         "close": close.ravel(), "volume": 1_000_000.0})


class LiveCheckTest(unittest.TestCase):
    def test_a_run_during_market_hours_has_no_finished_price_for_that_day(self):
        during = lc.timing({"timestamp_utc": "2026-11-13T20:43:00+00:00"})
        self.assertEqual(during, (True, pd.Timestamp("2026-11-12"), pd.Timestamp("2026-11-13")))
        before = lc.timing({"timestamp_utc": "2026-12-11T06:53:00+00:00"})
        self.assertEqual(before[:2], (False, pd.Timestamp("2026-12-10")))
        after = lc.timing({"timestamp_utc": "2026-11-27T22:25:00+00:00"})
        self.assertEqual(after[:2], (False, pd.Timestamp("2026-11-27")))

    def test_prices_after_the_chosen_day_are_never_used(self):
        px = prices()
        changed = px.copy()
        changed.loc[changed["date"] > "2026-11-01", "close"] *= 3
        day = pd.Timestamp("2026-11-01")
        pd.testing.assert_series_equal(lc.replay(px, day, Model()), lc.replay(changed, day, Model()))

    def test_spy_is_used_as_benchmark_but_never_ranked(self):
        self.assertNotIn("SPY", lc.replay(prices(), pd.Timestamp("2026-12-10"), Model()).index)

    def test_identical_scores_match_completely(self):
        scores = lc.replay(prices(), pd.Timestamp("2026-12-10"), Model())
        out = lc.match(scores, scores)
        self.assertEqual((out["top"], out["bottom"]), (1.0, 1.0))
        self.assertAlmostEqual(out["order"], 1.0)

    def test_thinly_traded_stocks_can_be_left_out_as_in_training(self):
        px = prices()
        px.loc[px["ticker"] == "T00", "volume"] = 1.0
        day = pd.Timestamp("2026-12-10")
        self.assertIn("T00", lc.replay(px, day, Model()).index)
        self.assertNotIn("T00", lc.replay(px, day, Model(), liquidity=True).index)


if __name__ == "__main__":
    unittest.main()
