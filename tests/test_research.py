"""Tests for the offline research scripts in research/ using synthetic data
(no network, no data files, no API keys). They check the portfolio construction
and statistics code, so the research results can be trusted. Run from the repo
root:
    python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research"))

import evaluate  # noqa: E402
import neutral_research as nr  # noqa: E402
import simple_baselines as sb  # noqa: E402


def one_date_frame(n=200, n_sectors=5, seed=0):
    """One date, n stocks, equal-size sectors, random scores and betas."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "date": pd.Timestamp("2025-01-02"),
        "ticker": [f"T{i:03d}" for i in range(n)],
        "sector": [f"S{i % n_sectors}" for i in range(n)],
        "predicted_score": rng.normal(size=n),
        "rolling_beta": rng.uniform(0.5, 1.5, n),
        "actual_forward_return": rng.normal(0, 0.05, n),
    })


class TestPortfolioWeights(unittest.TestCase):
    def test_baseline_legs_sum_to_plus_and_minus_one(self):
        g = one_date_frame()
        w = nr.w_baseline(g)
        self.assertAlmostEqual(w[w > 0].sum(), 1.0)
        self.assertAlmostEqual(w[w < 0].sum(), -1.0)
        self.assertEqual(int((w > 0).sum()), 20)      # top decile of 200
        self.assertEqual(int((w < 0).sum()), 20)      # bottom decile of 200

    def test_baseline_longs_have_the_highest_scores(self):
        g = one_date_frame()
        w = nr.w_baseline(g).reindex(g["ticker"])
        longs = g.loc[w.values > 0, "predicted_score"]
        shorts = g.loc[w.values < 0, "predicted_score"]
        self.assertGreater(longs.min(), g["predicted_score"].quantile(0.89))
        self.assertLess(shorts.max(), g["predicted_score"].quantile(0.11))

    def test_sector_neutral_has_zero_net_weight_in_every_sector(self):
        g = one_date_frame()
        w = nr.w_sector_neutral(g)
        sector = g.set_index("ticker")["sector"].reindex(w.index)
        net = w.groupby(sector.values).sum()
        self.assertTrue((net.abs() < 1e-12).all())
        self.assertAlmostEqual(w[w > 0].sum(), 1.0)
        self.assertAlmostEqual(w[w < 0].sum(), -1.0)

    def test_sector_neutral_skips_tiny_sectors(self):
        g = one_date_frame(n=100, n_sectors=4)
        g.loc[g.index[:3], "sector"] = "TINY"          # 3 names, below the minimum of 5
        w = nr.w_sector_neutral(g)
        tiny = g.loc[g["sector"] == "TINY", "ticker"]
        self.assertTrue((w[tiny.values] == 0).all())


class TestBetaHedge(unittest.TestCase):
    def test_hedge_sets_net_beta_to_zero(self):
        g = one_date_frame()
        w = nr.w_baseline(g)
        beta = g.set_index("ticker")["rolling_beta"].copy()
        long_names = w[w > 0].index
        beta[long_names] = beta[long_names] + 0.2      # longs a bit riskier than shorts
        hedged, ratio = nr.beta_hedge(w, beta)
        self.assertGreater(ratio, 1.0)
        self.assertAlmostEqual(float((hedged * beta.reindex(hedged.index)).sum()), 0.0, places=9)

    def test_hedge_scale_is_capped(self):
        g = one_date_frame()
        w = nr.w_baseline(g)
        beta = pd.Series(0.5, index=g["ticker"])
        beta[w[w > 0].index] = 3.0                     # would need a 6x short leg
        _, ratio = nr.beta_hedge(w, beta)
        self.assertEqual(ratio, nr.BETA_RATIO_LIMITS[1])


class TestStatistics(unittest.TestCase):
    def test_baseline_matches_evaluate_py_when_universe_is_constant(self):
        rng = np.random.default_rng(1)
        dates = pd.bdate_range("2024-01-02", periods=201)
        tickers = [f"T{i:03d}" for i in range(100)]
        df = pd.DataFrame({
            "date": np.repeat(dates, 100),
            "ticker": np.tile(tickers, len(dates)),
            "predicted_score": rng.normal(size=len(dates) * 100),
            "actual_forward_return": rng.normal(0.002, 0.04, len(dates) * 100),
        })
        ref = evaluate.backtest_long_short(df)
        rdates = np.sort(df["date"].unique())[::nr.HORIZON]
        series, _, _ = nr.run_variant(df, rdates, nr.w_baseline, False)
        spy = pd.Series(rng.normal(0.004, 0.03, len(rdates)), index=rdates)   # any non-constant series
        mine = nr.summarize(series, spy)
        self.assertAlmostEqual(mine["sharpe"], ref["sharpe_ratio"], places=9)
        self.assertAlmostEqual(mine["max_drawdown"], ref["max_drawdown"], places=9)

    def test_summarize_recovers_known_beta_and_alpha(self):
        rng = np.random.default_rng(2)
        idx = pd.date_range("2020-01-01", periods=400, freq="10D")
        spy = pd.Series(rng.normal(0.005, 0.03, 400), index=idx)
        strat = 0.002 + 0.5 * spy + rng.normal(0, 0.002, 400)
        m = nr.summarize(strat, spy)
        self.assertAlmostEqual(m["beta"], 0.5, delta=0.03)
        self.assertAlmostEqual(m["alpha_ann"], 0.002 * nr.PERIODS_PER_YEAR, delta=0.02)
        self.assertGreater(m["alpha_t"], 3)

    def test_pure_noise_has_no_significant_alpha(self):
        rng = np.random.default_rng(3)
        idx = pd.date_range("2020-01-01", periods=200, freq="10D")
        spy = pd.Series(rng.normal(0.005, 0.03, 200), index=idx)
        strat = pd.Series(rng.normal(0, 0.01, 200), index=idx)
        self.assertLess(abs(nr.summarize(strat, spy)["alpha_t"]), 3)


class TestSimpleBaselines(unittest.TestCase):
    def test_rank_ic_is_one_for_a_perfect_score_and_near_zero_for_noise(self):
        rng = np.random.default_rng(4)
        n_dates, n = 40, 80
        dfr = pd.DataFrame({
            "date": np.repeat(pd.bdate_range("2024-01-02", periods=n_dates), n),
            "actual_forward_return": rng.normal(size=n_dates * n),
        })
        perfect, _ = sb.rank_ic(dfr, dfr["actual_forward_return"].values)
        noise, _ = sb.rank_ic(dfr, rng.normal(size=len(dfr)))
        self.assertAlmostEqual(perfect, 1.0)
        self.assertLess(abs(noise), 0.05)

    def test_rule_directions_are_fixed_as_documented(self):
        expected = {"mom_12_1": 1, "mom_6_1": 1, "mom_1m_reversal": -1, "vol_60d": -1,
                    "vol_120d": -1, "rolling_beta": -1, "dist_52w_high": 1, "rsi_14": 1}
        actual = {feat: sign for feat, sign in sb.SINGLE_FEATURES.values()}
        self.assertEqual(actual, expected)
        self.assertNotIn("ma_50_200_cross", actual)    # two-valued feature: deciles are meaningless

    def test_build_scores_applies_the_direction(self):
        cols = {f"{f}_cs": [0.1, 0.9] for f, _ in sb.SINGLE_FEATURES.values()}
        cols.update({"mom_12_1_cs": [0.1, 0.9], "dist_52w_high_cs": [0.1, 0.9],
                     "vol_60d_cs": [0.1, 0.9], "predicted_score": [5.0, 6.0]})
        scores = sb.build_scores(pd.DataFrame(cols))
        self.assertEqual(list(scores["Low volatility 60d"]), [-0.1, -0.9])
        self.assertEqual(list(scores["Momentum 12-1 (buy winners)"]), [0.1, 0.9])
        self.assertEqual(list(scores["LightGBM model (live)"]), [5.0, 6.0])


if __name__ == "__main__":
    unittest.main()
