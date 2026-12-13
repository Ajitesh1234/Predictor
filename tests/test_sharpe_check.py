"""Tests for research/sharpe_check.py. Synthetic numbers, no network."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
import sharpe_check as sc  # noqa: E402

DATES = pd.to_datetime(["2020-01-01", "2020-01-15", "2020-01-29", "2020-02-12"])
RETS = pd.Series([0.02, -0.01, 0.03, 0.00], index=DATES)


class SharpeTest(unittest.TestCase):
    def test_standard_sharpe_is_average_over_spread_scaled_to_a_year(self):
        expected = 0.01 / RETS.std(ddof=1) * np.sqrt(25.2)
        self.assertAlmostEqual(sc.standard_sharpe(RETS), expected)

    def test_cash_interest_is_subtracted_when_given(self):
        cash = pd.Series(0.01, index=DATES)
        self.assertAlmostEqual(sc.standard_sharpe(RETS, cash), 0.0)

    def test_cash_interest_uses_the_latest_rate_known_on_each_date(self):
        rates = pd.Series([2.52, 5.04], index=pd.to_datetime(["2019-12-31", "2020-01-20"]))  # % a year
        out = sc.cash_per_period(rates, DATES)
        np.testing.assert_allclose(out.values, [0.001, 0.001, 0.002, 0.002])

    def test_no_rates_gives_no_number_not_a_wrong_one(self):
        self.assertIsNone(sc.cash_per_period(pd.Series(dtype=float), DATES))


if __name__ == "__main__":
    unittest.main()
