"""Tests for research/weakness_tests.py. Synthetic data, no network."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
import weakness_tests as wt  # noqa: E402


def data(n_dates=60, n=100, skill=0.0, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    frames = []
    for d in dates:
        ret = rng.normal(0, 0.03, n)
        frames.append(pd.DataFrame({
            "date": d, "ticker": [f"T{i:03d}" for i in range(n)], "sector": ["X", "Y"] * (n // 2),
            "predicted_score": skill * ret + rng.normal(0, 0.01, n),
            "actual_forward_return": ret, "rolling_beta": np.linspace(0.5, 1.5, n)}))
    return pd.concat(frames, ignore_index=True)


class MonkeyTest(unittest.TestCase):
    def test_a_model_that_sees_the_future_beats_every_monkey(self):
        out = wt.monkey_test(data(skill=1.0), draws=100)
        for row in out.values():
            self.assertEqual(row["beats"], 1.0)

    def test_a_model_with_no_skill_is_an_ordinary_monkey(self):
        out = wt.monkey_test(data(n_dates=200, skill=0.0), draws=300)
        self.assertTrue(0.01 < out[("long/short", "any stock")]["beats"] < 0.99)

    def test_matched_monkeys_pick_from_the_same_risk_group_as_the_model(self):
        buckets = np.repeat(np.arange(5), 20)
        picks = wt.random_picks(np.random.default_rng(1), 50, buckets, np.array([80, 81, 99]))
        self.assertTrue((buckets[picks] == 4).all())
        self.assertTrue(all(len(set(row)) == 3 for row in picks))


class WinnersAndShelfLifeTest(unittest.TestCase):
    def test_contributions_add_up_and_name_the_lucky_stock(self):
        df = data(n_dates=40)
        df.loc[df["ticker"] == "T007", ["predicted_score", "actual_forward_return"]] = [9.0, 0.5]
        out = wt.contributions(df)
        self.assertEqual(out.idxmax(), "T007")
        model = wt.model_returns(df)["long/short"]
        self.assertAlmostEqual(out.sum(), model.sum() / 10)

    def test_shelf_life_finds_a_signal_that_only_lasts_one_day(self):
        rng = np.random.default_rng(2)
        days = pd.bdate_range("2020-01-01", periods=200)
        score = rng.normal(size=(200, 60))
        moves = rng.normal(0, 0.01, (200, 60))
        moves[1:] += 0.01 * score[:-1]  # today's score moves tomorrow's price only
        close = pd.DataFrame(100 * np.cumprod(1 + moves, axis=0), index=days,
                             columns=[f"T{i:02d}" for i in range(60)])
        scores = pd.DataFrame(score, index=days, columns=close.columns).stack().rename("predicted_score")
        scores = scores.rename_axis(["date", "ticker"]).reset_index()
        out = wt.shelf_life(scores, close, horizons=(1, 20))
        self.assertGreater(out.loc[1, "ic"], 0.4)
        self.assertLess(out.loc[20, "ic"], out.loc[1, "ic"] / 2)


if __name__ == "__main__":
    unittest.main()
