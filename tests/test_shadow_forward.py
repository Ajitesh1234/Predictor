"""Tests for research/shadow_forward.py. Made-up log records, no network."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "research")]
import shadow_forward as sf  # noqa: E402


def record(date, a, b, c, d, picks=("A", "D")):
    """Four stocks with their logged prices; picks = (bought, shorted)."""
    prices = dict(A=a, B=b, C=c, D=d)
    ranked = [{"ticker": t, "close": p, "alpha_score": 1.0 if t == picks[0] else -1.0 if t == picks[1] else 0.0,
               "target_weight": 0.01 if t == picks[0] else -0.01 if t == picks[1] else 0.0}
              for t, p in prices.items()]
    return {"date": date, "timestamp_utc": date + "T06:00:00+00:00", "ranked_list": ranked}


LOG = [record("2026-11-27", 50, 100, 100, 100),           # before the start: must be ignored
       record("2026-12-11", 100, 100, 100, 100),
       record("2026-12-25", 110, 100, 100, 90, picks=("B", "C")),
       record("2027-01-08", 121, 120, 90, 90)]


class SizingTest(unittest.TestCase):
    def test_jumpier_stocks_get_less_money_and_each_side_stays_half(self):
        w = sf.sized_weights(sf.books(LOG[1])["long_short"].reindex(["A", "D"]), pd.Series({"A": 0.01, "D": 0.04}))
        self.assertAlmostEqual(w["A"], 0.5)
        self.assertAlmostEqual(w["D"], -0.5)
        two = pd.Series({"A": 0.25, "B": 0.25, "C": -0.25, "D": -0.25})
        w = sf.sized_weights(two, pd.Series({"A": 0.01, "B": 0.03, "C": 0.02, "D": 0.02}))
        self.assertAlmostEqual(w["A"], 0.375)
        self.assertAlmostEqual(w["B"], 0.125)
        self.assertAlmostEqual(w[w < 0].sum(), -0.5)

    def test_a_stock_without_history_gets_the_typical_risk(self):
        two = pd.Series({"A": 0.25, "B": 0.25})
        w = sf.sized_weights(two, pd.Series({"A": 0.02}))
        self.assertAlmostEqual(w["A"], w["B"])

    def test_volatility_uses_only_prices_known_at_the_rebalance(self):
        days = pd.bdate_range("2026-09-01", "2027-01-15")
        px = pd.DataFrame({"A": 100 + np.arange(len(days)) % 2}, index=days, dtype=float)
        px.loc[px.index >= "2026-12-25", "A"] = 500.0  # a later jump must not be seen
        vol = sf.volatility(px, record("2026-12-25", 1, 1, 1, 1))
        self.assertLess(vol["A"], 0.02)

    def test_sized_version_counts_only_from_its_own_start_date(self):
        out = sf.sized(LOG, lambda rec: pd.Series(dtype=float), cost_bps=0)
        self.assertEqual(list(out.index), ["2026-12-25"])
        self.assertAlmostEqual(out.loc["2026-12-25", "sized"], out.loc["2026-12-25", "plain"])


class ShadowTest(unittest.TestCase):
    def test_only_periods_from_the_start_date_count(self):
        out = sf.ten_day(LOG, cost_bps=0)
        self.assertEqual(list(out.index), ["2026-12-11", "2026-12-25"])

    def test_books_use_the_picks_made_at_the_start_of_each_period(self):
        out = sf.ten_day(LOG, cost_bps=0)
        self.assertAlmostEqual(out.loc["2026-12-11", "long_short"], 0.5 * 0.10 - 0.5 * -0.10)
        self.assertAlmostEqual(out.loc["2026-12-11", "long_only"], 0.10)
        self.assertAlmostEqual(out.loc["2026-12-25", "long_only"], 0.20)   # B was picked
        self.assertAlmostEqual(out.loc["2026-12-11", "all_stocks"], 0.0)

    def test_trading_cost_is_charged_on_what_changes(self):
        free, paid = sf.ten_day(LOG, 0), sf.ten_day(LOG, 100)
        cost = (free - paid)
        self.assertAlmostEqual(cost["long_only"].iloc[0], 0.01)  # buy everything once
        self.assertAlmostEqual(cost["long_only"].iloc[1], 0.02)  # sell A, buy B

    def test_twenty_day_book_keeps_the_first_picks_for_two_periods(self):
        out = sf.twenty_day(LOG, cost_bps=0)
        self.assertAlmostEqual(out.loc["2026-12-11", "hold20"], 0.5 * 0.21 - 0.5 * -0.10)
        self.assertAlmostEqual(out.loc["2026-12-11", "hold10"], (1 + 0.10) * (1 + 0.15) - 1)

    def test_a_huge_price_jump_is_flagged_as_a_possible_split(self):
        log = [LOG[1], record("2026-12-25", 25, 100, 100, 100)]
        self.assertEqual(sf.suspect_moves(log), ["2026-12-11 A -75%"])

    def test_no_verdict_before_enough_periods(self):
        self.assertIn("TOO EARLY", sf.verdict(pd.Series([0.1] * 23), pd.Series([0.0] * 23), 24))
        good = pd.Series(np.tile([0.02, 0.03], 12))
        self.assertIn("PROMISING", sf.verdict(good, pd.Series(np.tile([0.0, 0.0], 12)), 24))
        self.assertIn("NOT SHOWN", sf.verdict(pd.Series(np.tile([0.05, -0.05], 12)),
                                              pd.Series(np.zeros(24)), 24))


if __name__ == "__main__":
    unittest.main()
