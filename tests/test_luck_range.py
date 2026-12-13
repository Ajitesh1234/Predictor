"""Tests for research/luck_range.py. Synthetic returns, no network."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
import luck_range as lr  # noqa: E402


def returns(n, seed=0, mean=0.005):
    return np.random.default_rng(seed).normal(mean, 0.03, n)


class LuckRangeTest(unittest.TestCase):
    def test_sharpe_matches_the_way_the_readme_reports_it(self):
        r = returns(100)
        yearly = np.prod(1 + r) ** (25.2 / 100) - 1
        self.assertAlmostEqual(lr.sharpe(r[None, :])[0], yearly / (r.std(ddof=1) * np.sqrt(25.2)))

    def test_resamples_are_made_of_unbroken_runs_of_periods(self):
        idx = lr.block_indices(n=60, block=6, draws=50, seed=1)
        self.assertEqual(idx.shape, (50, 60))
        steps = np.diff(idx.reshape(50, 10, 6), axis=2) % 60
        self.assertTrue((steps == 1).all())

    def test_more_history_gives_a_narrower_range(self):
        def width(n):
            s = lr.sharpe(returns(n)[lr.block_indices(n, 6, 2000, 0)])
            return np.percentile(s, 97.5) - np.percentile(s, 2.5)
        self.assertLess(width(720), width(60))

    def test_a_book_is_never_ahead_of_itself(self):
        r = pd.Series(returns(120))
        out = lr.compare([r], [r])
        self.assertEqual(out["ahead"], 0.0)
        self.assertLess(out["low"], out["sharpe"])
        self.assertGreater(out["high"], out["sharpe"])

    def test_the_same_run_twice_gives_the_same_numbers(self):
        a, b = [pd.Series(returns(120, 1))], [pd.Series(returns(120, 2))]
        self.assertEqual(lr.compare(a, b), lr.compare(a, b))


if __name__ == "__main__":
    unittest.main()
