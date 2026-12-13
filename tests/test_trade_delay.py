"""Tests for research/trade_delay.py. Synthetic prices, no network."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
import trade_delay as td  # noqa: E402


def prices(n=30):
    dates = pd.bdate_range("2020-01-01", periods=n)
    frames = []
    for ticker, base in (("A", 100.0), ("B", 500.0)):
        close = base + np.arange(n)
        frames.append(pd.DataFrame({"date": dates, "ticker": ticker, "open": close - 0.5, "close": close}))
    return pd.concat(frames, ignore_index=True)


class EntryReturnTest(unittest.TestCase):
    def setUp(self):
        out = td.entry_returns(prices())
        self.first = out[out["ticker"] == "A"].iloc[0]

    def test_current_backtest_buys_at_the_signal_close(self):
        self.assertAlmostEqual(self.first["at_signal"], 110 / 100 - 1)

    def test_next_open_buys_and_sells_one_session_later_at_the_open(self):
        self.assertAlmostEqual(self.first["next_open"], 110.5 / 100.5 - 1)

    def test_next_close_buys_and_sells_one_session_later(self):
        self.assertAlmostEqual(self.first["next_close"], 111 / 101 - 1)

    def test_one_stock_never_borrows_another_stocks_prices(self):
        out = td.entry_returns(prices())
        last_of_a = out[out["ticker"] == "A"].iloc[-11:]
        self.assertTrue(last_of_a["next_close"].isna().all())

    def test_alignment_check_rejects_data_from_a_different_download(self):
        ret = pd.Series([0.01, 0.02, -0.03])
        self.assertTrue(td.aligned(ret, ret + 0.0001))
        self.assertFalse(td.aligned(ret, ret + 0.01))


if __name__ == "__main__":
    unittest.main()
