"""Tests for research/holding_period.py. Synthetic data, no network."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
import cost_longonly as cl  # noqa: E402
import holding_period as hp  # noqa: E402


def data(n_dates=80, n=60, flip=False):
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    frames = []
    for i, d in enumerate(dates):
        score = np.arange(n, dtype=float)
        if flip and (i // 10) % 2:  # opposite picks every other 10 days
            score = -score
        r10 = rng.normal(0, 0.03, n)
        frames.append(pd.DataFrame({"date": d, "ticker": [f"T{j:02d}" for j in range(n)],
                                    "predicted_score": score, "actual_forward_return": r10,
                                    "forward_20": rng.normal(0, 0.04, n)}))
    return pd.concat(frames, ignore_index=True)


class HoldingPeriodTest(unittest.TestCase):
    def test_ten_day_book_matches_the_existing_cost_code_compounded_in_pairs(self):
        df = data()
        dates = np.sort(df["date"].unique())
        singles, _ = cl.run_book(df, dates[0::10], "long_short", None, 10)
        pairs = (1 + singles.values[0::2]) * (1 + singles.values[1::2]) - 1
        out = hp.compare(df, offset=0, cost_bps=10)
        np.testing.assert_allclose(out["hold10"].values, pairs[: len(out)])

    def test_both_books_cover_the_same_periods(self):
        out = hp.compare(data(), offset=7, cost_bps=10)
        self.assertEqual(out["hold10"].notna().sum(), out["hold20"].notna().sum())
        self.assertEqual(len(out), 4)

    def test_holding_longer_saves_cost_when_picks_keep_changing(self):
        free = hp.compare(data(flip=True), 0, 0)
        paid = hp.compare(data(flip=True), 0, 100)
        cost10 = (free["hold10"] - paid["hold10"]).iloc[1:].mean()
        cost20 = (free["hold20"] - paid["hold20"]).iloc[1:].mean()
        self.assertGreater(cost10, cost20 + 0.01)

    def test_pass_rule_needs_all_three(self):
        self.assertTrue(hp.passes(0.5, 0.6, 16, 2.6))
        self.assertFalse(hp.passes(0.6, 0.5, 16, 2.6))
        self.assertFalse(hp.passes(0.5, 0.6, 15, 2.6))
        self.assertFalse(hp.passes(0.5, 0.6, 16, 2.4))


if __name__ == "__main__":
    unittest.main()
