"""Tests for research/earnings_test.py. Apple's reported figures ($m), laid out as SEC filings are."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
import earnings_test as et  # noqa: E402


def filing(filed, *periods):
    return [("net_income", 0, pd.Timestamp(s), pd.Timestamp(e), pd.Timestamp(filed), v) for s, e, v in periods]


FY19, FY20, FY21 = "2018-09-30", "2019-09-29", "2020-09-27"
ROWS = (
    filing("2019-10-31", (FY19, "2019-09-28", 55256))
    + filing("2019-07-31", (FY19, "2019-06-29", 41570))
    + filing("2020-01-29", (FY19, "2018-12-29", 19965), (FY20, "2019-12-28", 22236))
    + filing("2020-05-01", (FY19, "2019-03-30", 31526), (FY20, "2020-03-28", 33485))
    + filing("2020-07-31", (FY19, "2019-06-29", 41570), (FY20, "2020-06-27", 44738))
    + filing("2020-10-30", (FY20, "2020-09-26", 57411))
    + filing("2021-01-28", (FY20, "2019-12-28", 22236), (FY21, "2020-12-26", 28755))
    + filing("2021-04-29", (FY20, "2020-03-28", 33485), (FY21, "2021-03-27", 52385))
    + filing("2021-07-28", (FY20, "2020-06-27", 44738), (FY21, "2021-06-26", 74129))
    + filing("2021-10-29", (FY20, "2020-09-26", 57411), (FY21, "2021-09-25", 94680))
)
FACTS = pd.DataFrame(ROWS, columns=["concept", "priority", "start", "end", "filed", "val"])


class EarningsChangeTest(unittest.TestCase):
    def setUp(self):
        self.snaps = et.change_snapshots(FACTS).set_index("filed")["change"]

    def test_ordinary_quarter_is_compared_with_the_same_quarter_last_year(self):
        self.assertEqual(self.snaps[pd.Timestamp("2021-01-28")], 28755 - 22236)

    def test_fourth_quarter_is_worked_out_from_the_annual_report(self):
        self.assertEqual(self.snaps[pd.Timestamp("2021-10-29")], (94680 - 74129) - (57411 - 44738))

    def test_first_filings_without_history_give_no_value(self):
        self.assertTrue(np.isnan(self.snaps[pd.Timestamp("2019-07-31")]))

    def test_a_gap_in_the_quarters_gives_no_value_instead_of_a_wrong_one(self):
        no_q2 = FACTS[FACTS["filed"] != pd.Timestamp("2021-04-29")]
        out = et.change_snapshots(no_q2).set_index("filed")["change"]
        self.assertTrue(np.isnan(out[pd.Timestamp("2021-07-28")]))

    def test_the_number_appears_only_after_filing_and_later_expires(self):
        days = pd.DataFrame({"date": pd.to_datetime(["2021-01-28", "2021-01-29"]), "ticker": "AAPL"})
        out = et.on_days(days, et.change_snapshots(FACTS[FACTS["filed"] <= "2021-01-28"]))
        self.assertNotEqual(out["change"].iloc[0], 28755 - 22236)
        self.assertEqual(out["change"].iloc[1], 28755 - 22236)
        late = pd.DataFrame({"date": pd.to_datetime(["2021-09-01"]), "ticker": "AAPL"})
        self.assertTrue(np.isnan(et.on_days(late, et.change_snapshots(
            FACTS[FACTS["filed"] <= "2021-01-28"]))["change"].iloc[0]))


class PassRuleTest(unittest.TestCase):
    def test_all_four_conditions_are_needed(self):
        self.assertTrue(et.passes(0.003, 2.6, 0.4, 0.5, 5))
        self.assertFalse(et.passes(0.003, 2.2, 0.4, 0.5, 5))
        self.assertFalse(et.passes(0.003, 2.6, 0.5, 0.4, 5))
        self.assertFalse(et.passes(0.003, 2.6, 0.4, 0.5, 4))
        self.assertFalse(et.passes(-0.003, -2.6, 0.4, 0.5, 5))


if __name__ == "__main__":
    unittest.main()
