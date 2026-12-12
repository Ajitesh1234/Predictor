"""Tests for research/cost_longonly.py. Synthetic data, no network."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import cost_longonly as cl  # noqa: E402
import neutral_research as nr  # noqa: E402


def make_data(n_dates=4, n=60, seed=1, fixed_scores=False):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates)
    frames = [pd.DataFrame({
        "date": d, "ticker": [f"T{i:02d}" for i in range(n)],
        "predicted_score": np.arange(n) if fixed_scores else rng.random(n),
        "actual_forward_return": rng.normal(0, 0.03, n)}) for d in dates]
    return pd.concat(frames, ignore_index=True), dates.values, pd.Series(0.01, index=dates)


class CostAndLongOnlyTest(unittest.TestCase):
    def test_long_short_at_10bps_matches_the_existing_research_code(self):
        df, dates, spy = make_data()
        mine, _ = cl.run_book(df, dates, "long_short", spy, 10)
        theirs = nr.run_variant(df, dates, nr.w_baseline, False)[0]
        np.testing.assert_allclose(mine.values, theirs.values)

    def test_long_only_is_fully_invested_in_the_top_decile(self):
        df, dates, spy = make_data()
        rets, _ = cl.run_book(df, dates, "long_only", spy, 0)
        first = df[df["date"] == dates[0]].nlargest(6, "predicted_score")
        self.assertAlmostEqual(rets.iloc[0], first["actual_forward_return"].mean())

    def test_hedged_book_is_half_top_decile_minus_half_spy(self):
        df, dates, spy = make_data()
        rets, _ = cl.run_book(df, dates, "long_spy_hedge", spy, 0)
        first = df[df["date"] == dates[0]].nlargest(6, "predicted_score")
        self.assertAlmostEqual(rets.iloc[0], 0.5 * first["actual_forward_return"].mean() - 0.5 * 0.01)

    def test_cost_is_charged_only_on_what_is_traded(self):
        df, dates, spy = make_data(fixed_scores=True)  # same stocks picked every time
        for book in cl.BOOKS:
            free, _ = cl.run_book(df, dates, book, spy, 0)
            paid, _ = cl.run_book(df, dates, book, spy, 100)
            self.assertAlmostEqual(free.iloc[0] - paid.iloc[0], 0.01, msg=book)  # opening trade
            np.testing.assert_allclose(free.values[1:], paid.values[1:], err_msg=book)


if __name__ == "__main__":
    unittest.main()
