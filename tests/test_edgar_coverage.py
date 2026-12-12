"""Tests for research/edgar_coverage.py. Fake SEC data, no network."""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import edgar_coverage as ec  # noqa: E402


def fact(start, end, filed, val):
    f = {"end": end, "filed": filed, "val": val}
    if start:
        f["start"] = start
    return f


def table(**tags):
    """Build a fake companyfacts reply: tag name -> list of facts."""
    return ec.rows_from_facts({"facts": {"us-gaap": {t: {"units": {"USD": f}} for t, f in tags.items()}}})


def concept(df, name):
    return df[df["concept"] == name]


ANNUAL = fact("2022-01-01", "2022-12-31", "2023-02-20", 100)
Q1_PRIOR = fact("2022-01-01", "2022-03-31", "2022-05-01", 20)
Q1 = fact("2023-01-01", "2023-03-31", "2023-05-01", 30)
INCOME = concept(table(NetIncomeLoss=[ANNUAL, Q1_PRIOR, Q1]), "net_income")


def T(day):
    return pd.Timestamp(day)


class TrailingTwelveMonthTest(unittest.TestCase):
    def test_right_after_the_annual_report_it_is_the_annual_figure(self):
        self.assertEqual(ec.ttm_value(INCOME, T("2023-03-31")), 100)

    def test_mid_year_adds_this_year_and_removes_the_same_months_last_year(self):
        self.assertEqual(ec.ttm_value(INCOME, T("2023-06-30")), 100 + 30 - 20)

    def test_nothing_is_visible_before_its_filing_date(self):
        self.assertIsNone(ec.ttm_value(INCOME, T("2023-02-19")))

    def test_a_restatement_counts_only_after_it_is_filed(self):
        df = concept(table(NetIncomeLoss=[ANNUAL, fact("2022-01-01", "2022-12-31", "2023-06-01", 90)]), "net_income")
        self.assertEqual(ec.ttm_value(df, T("2023-03-31")), 100)
        self.assertEqual(ec.ttm_value(df, T("2023-06-30")), 90)

    def test_old_data_is_treated_as_missing(self):
        self.assertIsNone(ec.ttm_value(INCOME, T("2024-06-30")))

    def test_missing_comparison_quarter_gives_missing_not_a_wrong_number(self):
        df = concept(table(NetIncomeLoss=[ANNUAL, Q1]), "net_income")
        self.assertIsNone(ec.ttm_value(df, T("2023-06-30")))

    def test_a_company_that_changes_tag_name_stays_one_series(self):
        df = concept(table(Revenues=[ANNUAL, Q1_PRIOR],
                           RevenueFromContractWithCustomerExcludingAssessedTax=[Q1]), "revenue")
        self.assertEqual(ec.ttm_value(df, T("2023-06-30")), 110)


class BalanceSheetTest(unittest.TestCase):
    def test_latest_filed_balance_is_used(self):
        df = concept(table(StockholdersEquity=[fact(None, "2022-12-31", "2023-02-20", 500),
                                               fact(None, "2023-03-31", "2023-05-01", 550)]), "equity")
        self.assertEqual(ec.instant_value(df, T("2023-04-30")), 500)
        self.assertEqual(ec.instant_value(df, T("2023-06-30")), 550)
        self.assertIsNone(ec.instant_value(df, T("2024-06-30")))


if __name__ == "__main__":
    unittest.main()
