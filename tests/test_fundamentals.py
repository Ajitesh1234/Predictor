"""Tests for research/fundamentals_test.py. Synthetic data, no network."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
import fundamentals_test as ft  # noqa: E402


def facts(rows):
    df = pd.DataFrame(rows, columns=["concept", "priority", "start", "end", "filed", "val"])
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c])
    return df


def report(end, filed, income=10, equity=100, shares=5):
    start = f"{end[:4]}-01-01"
    return [("net_income", 0, start, end, filed, income), ("op_cash_flow", 0, start, end, filed, 2 * income),
            ("equity", 0, None, end, filed, equity), ("shares", 0, None, end, filed, shares)]


def panel(*days, close=4.0, ticker="AAA"):
    return pd.DataFrame({"date": pd.to_datetime(days), "ticker": ticker, "raw_close": close})


NO_SPLITS = pd.Series(dtype=float, index=pd.DatetimeIndex([]))


def ratios(days, rows, splits=NO_SPLITS, close=4.0):
    return ft.ratios_for_ticker(panel(*days, close=close), ft.snapshots(facts(rows)), splits).set_index("date")


class RatioTest(unittest.TestCase):
    def test_a_report_is_used_only_from_the_day_after_it_is_filed(self):
        out = ratios(["2023-02-20", "2023-02-21"], report("2022-12-31", "2023-02-20"))
        self.assertTrue(np.isnan(out["earnings_yield"].iloc[0]))
        self.assertAlmostEqual(out["earnings_yield"].iloc[1], 10 / (4 * 5))
        self.assertAlmostEqual(out["cashflow_yield"].iloc[1], 20 / 20)
        self.assertAlmostEqual(out["book_to_price"].iloc[1], 100 / 20)
        self.assertAlmostEqual(out["roe"].iloc[1], 0.10)

    def test_market_value_is_right_on_both_sides_of_a_stock_split(self):
        # 4-for-1 split: Yahoo shows the old $400 price as $100 and the report still says 5 shares.
        splits = pd.Series([4.0], index=pd.to_datetime(["2023-06-01"]))
        out = ratios(["2023-03-01", "2023-07-03"], report("2022-12-31", "2023-02-20"), splits, close=100.0)
        np.testing.assert_allclose(out["book_to_price"], [100 / 2000, 100 / 2000])

    def test_old_reports_expire(self):
        out = ratios(["2023-12-01"], report("2022-12-31", "2023-02-20"))
        self.assertTrue(np.isnan(out["earnings_yield"].iloc[0]))

    def test_return_on_equity_is_blank_when_equity_is_negative(self):
        out = ratios(["2023-03-01"], report("2022-12-31", "2023-02-20", equity=-50))
        self.assertTrue(np.isnan(out["roe"].iloc[0]))


class MergeTest(unittest.TestCase):
    def test_an_old_column_with_the_same_name_is_replaced_not_duplicated(self):
        # features_dataset already has its own patchy "roe" from the price pipeline
        data = panel("2023-03-01", "2023-03-02").assign(roe=999.0)
        new = ratios(["2023-03-01", "2023-03-02"], report("2022-12-31", "2023-02-20")).reset_index()
        out = ft.add_ratios(data, new)
        np.testing.assert_allclose(out["roe"], [0.10, 0.10])
        self.assertEqual(len(out), 2)
        self.assertIn("roe_cs", out.columns)


class ModelTest(unittest.TestCase):
    def test_walk_forward_finds_a_useful_extra_feature(self):
        rng = np.random.default_rng(0)
        dates = pd.bdate_range("2020-01-01", periods=150)
        df = pd.DataFrame({"date": np.repeat(dates, 60), "ticker": [f"T{i}" for i in range(60)] * 150})
        df["noise"], df["useful"] = rng.random(len(df)), rng.random(len(df))
        df["actual_forward_return"] = df["useful"] + rng.normal(0, 0.3, len(df))
        df["label_rank"] = df.groupby("date")["actual_forward_return"].rank(pct=True)
        weak = ft.walk_forward(df, ["noise"])
        strong = ft.walk_forward(df, ["noise", "useful"])
        self.assertGreater(ft.compute_ic(strong).mean(), ft.compute_ic(weak).mean() + 0.3)
        self.assertGreater(strong["date"].min(), df["date"].min())  # first block is never predicted

    def test_pass_rule_needs_both_a_clear_ic_gain_and_a_better_sharpe(self):
        self.assertTrue(ft.passes(0.01, 2.5, 0.6, 0.7))
        self.assertFalse(ft.passes(0.01, 1.5, 0.6, 0.7))
        self.assertFalse(ft.passes(0.01, 2.5, 0.7, 0.6))
        self.assertFalse(ft.passes(-0.01, -2.5, 0.6, 0.7))


if __name__ == "__main__":
    unittest.main()
