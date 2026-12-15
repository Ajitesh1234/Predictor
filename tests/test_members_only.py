"""Tests for research/members_only.py. Synthetic data, no network."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
import members_only as mo  # noqa: E402

JOINED = pd.Series({"OLD": pd.Timestamp("2001-01-01"), "NEW": pd.Timestamp("2025-12-22")})


def rows(*pairs):
    return pd.DataFrame({"date": pd.to_datetime([d for d, _ in pairs]), "ticker": [t for _, t in pairs]})


class MembershipTest(unittest.TestCase):
    def test_a_stock_counts_only_from_the_day_it_joined(self):
        df = rows(("2025-12-19", "NEW"), ("2025-12-22", "NEW"), ("2018-01-02", "OLD"), ("2018-01-02", "XXX"),
                  ("2018-01-02", "SPY"))
        self.assertEqual(mo.is_member(df, JOINED).tolist(), [False, True, True, False, False])

    def test_ranks_are_worked_out_again_among_members_only(self):
        day = "2018-01-02"
        df = rows((day, "OLD"), (day, "NEW"), (day, "SPY"))
        for c in mo.ft.FEATURE_COLUMNS:
            df[c] = [1.0, 2.0, 3.0]
        df["actual_forward_return"] = [0.01, 0.50, 0.02]
        out = mo.restrict_for_training(df, JOINED)
        self.assertEqual(out["ticker"].tolist(), ["OLD", "SPY"])
        self.assertEqual(out["label_rank"].tolist(), [0.5, 1.0])
        self.assertEqual(out[f"{mo.ft.FEATURE_COLUMNS[0]}_cs"].tolist(), [0.5, 1.0])

    def test_every_stock_in_the_universe_has_a_join_date(self):
        joined = mo.join_dates()
        names = [t for t in (ROOT / "data" / "universe.txt").read_text().split() if t != "SPY"]
        self.assertEqual([t for t in names if t not in joined.index], [])
        self.assertEqual(joined["CVNA"], pd.Timestamp("2025-12-22"))

    def test_hindsight_winners_make_the_full_list_look_better(self):
        rng = np.random.default_rng(0)
        dates = pd.bdate_range("2020-01-01", periods=120)
        frames = []
        for d in dates:
            ret = rng.normal(0, 0.02, 80)
            ret[:8] += 0.03  # the future joiners: they rise strongly
            frames.append(pd.DataFrame({"date": d, "ticker": [f"T{i:02d}" for i in range(80)],
                                        "predicted_score": np.where(np.arange(80) < 8, 2.0, rng.random(80)),
                                        "actual_forward_return": ret}))
        full = pd.concat(frames, ignore_index=True)
        members = full[~full["ticker"].isin([f"T{i:02d}" for i in range(8)])]
        self.assertGreater(mo.measures(full)["ls_return"], mo.measures(members)["ls_return"] + 0.1)
        self.assertGreater(mo.measures(full)["all_return"], mo.measures(members)["all_return"])


if __name__ == "__main__":
    unittest.main()
