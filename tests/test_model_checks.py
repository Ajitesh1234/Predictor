"""Tests for research/model_checks.py. Synthetic data, no network."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
import model_checks as mc  # noqa: E402


def data(dates=150, n=60):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"date": np.repeat(pd.bdate_range("2020-01-01", periods=dates), n),
                       "ticker": [f"T{i:02d}" for i in range(n)] * dates})
    for c in mc.COLUMNS:
        df[c] = rng.random(len(df))
    df["actual_forward_return"] = df[mc.COLUMNS[0]] + rng.normal(0, 0.3, len(df))
    df["label_rank"] = df.groupby("date")["actual_forward_return"].rank(pct=True)
    return df


class ModelCheckTest(unittest.TestCase):
    def test_xray_finds_the_input_that_matters(self):
        df = data()
        _, table = mc.xray(df, df[["date", "ticker"]])
        self.assertEqual(table.index[0], mc.COLUMNS[0][:-3])
        self.assertGreater(table["lost"].iloc[0], 10 * abs(table["lost"].iloc[1]))

    def test_training_on_scrambled_answers_finds_nothing(self):
        df = data()
        out = mc.scrambled(df, df[["date", "ticker"]], times=1)
        self.assertLess(abs(out[0]["ic"]), 0.1)

    def test_lookahead_check_catches_an_input_that_peeks_ahead(self):
        rng = np.random.default_rng(1)
        dates = pd.bdate_range("2021-01-01", periods=600)
        df = pd.DataFrame({"date": np.repeat(dates, 12), "ticker": (["SPY"] + [f"T{i}" for i in range(11)]) * 600})
        df["close"] = 100 * np.exp(rng.normal(0, 0.01, len(df)))
        df["volume"] = 1e6
        built = mc.ft_live.compute_momentum_features(df)
        built = mc.ft_live.compute_volatility_features(built)
        built = mc.ft_live.compute_rolling_beta(built, benchmark_ticker="SPY")
        built = mc.ft_live.compute_technical_features(built).sort_values(["date", "ticker"]).reset_index(drop=True)
        honest = mc.lookahead(built)
        self.assertGreater(min(honest.values()), 0.99)
        first = mc.ft.FEATURE_COLUMNS[0]
        cheat = built.copy()
        cheat[first] = cheat.groupby("ticker")["close"].shift(-5) / cheat["close"] - 1
        self.assertLess(mc.lookahead(cheat)[first], 0.5)


if __name__ == "__main__":
    unittest.main()
