"""Tests for holdout_eval.py using synthetic data (no network).

The metric code must reward a planted true signal, punish a reversed one, and
find nothing in pure noise. Run from the repo root:
    python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import holdout_eval as h  # noqa: E402

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "best_model.pkl")


def synthetic_eval(score_noise, n_days=400, n_stocks=100, seed=0):
    """Returns (eval frame, spy_fwd). Scores = true future return + noise."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2025-01-02", periods=n_days)
    rows = []
    for d in days:
        fwd = rng.normal(0.003, 0.05, n_stocks)
        score = fwd + rng.normal(0, score_noise, n_stocks) if score_noise is not None else rng.normal(0, 1, n_stocks)
        for i in range(n_stocks):
            rows.append((d, f"S{i:03d}", score[i], fwd[i]))
    ev = pd.DataFrame(rows, columns=["date", "ticker", "predicted_score", "actual_forward_return"])
    spy = pd.Series(rng.normal(0.004, 0.02, n_days), index=days)
    return ev, spy


class Ols(unittest.TestCase):
    def test_recovers_known_alpha_and_beta(self):
        rng = np.random.default_rng(1)
        x = rng.normal(0, 0.02, 400)
        y = 0.002 + 0.5 * x + rng.normal(0, 0.001, 400)
        g = h.ols_alpha_beta(y, x)
        self.assertAlmostEqual(g["beta"], 0.5, delta=0.02)
        self.assertAlmostEqual(g["alpha"], 0.002, delta=0.0003)
        self.assertGreater(g["t_alpha"], 5)

    def test_pure_noise_has_no_alpha(self):
        rng = np.random.default_rng(2)
        g = h.ols_alpha_beta(rng.normal(0, 0.02, 60), rng.normal(0, 0.02, 60))
        self.assertLess(abs(g["t_alpha"]), 3)


class Analyze(unittest.TestCase):
    def test_planted_signal_is_detected(self):
        ev, spy = synthetic_eval(score_noise=0.02)
        r = h.analyze(ev, spy)
        self.assertGreater(r["ic_mean"], 0.8)
        self.assertGreater(r["ls_mean"], 0.05)
        self.assertGreater(r["ls_t"], 5)
        self.assertEqual(r["deciles"].idxmax(), 10)
        self.assertEqual(r["deciles"].idxmin(), 1)
        self.assertEqual(r["n_periods"], len(range(0, 400, h.REBALANCE_DAYS)))

    def test_reversed_signal_has_negative_sign(self):
        ev, spy = synthetic_eval(score_noise=0.02)
        ev["predicted_score"] = -ev["predicted_score"]
        r = h.analyze(ev, spy)
        self.assertLess(r["ic_mean"], -0.8)
        self.assertLess(r["ls_mean"], -0.05)

    def test_noise_scores_find_nothing(self):
        ev, spy = synthetic_eval(score_noise=None)
        r = h.analyze(ev, spy)
        self.assertLess(abs(r["ic_mean"]), 0.03)
        self.assertLess(abs(r["ls_t"]), 3)

    def test_report_text_renders(self):
        ev, spy = synthetic_eval(score_noise=0.5)
        text = h.format_report(h.analyze(ev, spy))
        for needle in ("INFORMATION COEFFICIENT", "DECILE", "LONG-SHORT", "MARKET EXPOSURE", "BY QUARTER"):
            self.assertIn(needle, text)


@unittest.skipUnless(os.path.exists(MODEL_PATH), "frozen model not present")
class EndToEndSmoke(unittest.TestCase):
    def test_real_model_on_random_walks_scores_near_zero(self):
        import joblib

        rng = np.random.default_rng(3)
        days = pd.bdate_range("2023-10-02", "2026-08-06")
        frames = []
        for t in [f"R{i:03d}" for i in range(110)] + ["SPY"]:
            px = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(days))))
            frames.append(pd.DataFrame({"date": days, "ticker": t, "close": px,
                                        "volume": rng.integers(2_000_000, 9_000_000, len(days))}))
        frame = h.make_frame(pd.concat(frames, ignore_index=True))
        ev, spy = h.score_frame(frame, joblib.load(MODEL_PATH))

        self.assertGreater(len(ev), 10_000)
        self.assertGreaterEqual(ev["date"].min(), pd.Timestamp(h.HOLDOUT_START))
        self.assertNotIn("SPY", set(ev["ticker"]))
        self.assertFalse(ev[["predicted_score", "actual_forward_return"]].isna().any().any())
        r = h.analyze(ev, spy)
        self.assertLess(abs(r["ic_mean"]), 0.08)          # nothing to find in random walks
        self.assertGreater(r["n_periods"], 30)


if __name__ == "__main__":
    unittest.main()
