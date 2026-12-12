"""Tests for the SPY comparison in live_report.py. Fake prices, no network."""
import contextlib
import io
import json
import runpy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
from scipy import stats  # noqa: F401  (loaded before sys.modules is patched)

SCRIPT = Path(__file__).resolve().parents[1] / "live_report.py"


def record(stamp, spy=None):
    names = [("AAA", 2.0, 0.01), ("BBB", 1.0, 0.01), ("CCC", -1.0, -0.01), ("DDD", -2.0, -0.01)]
    ranked = [{"ticker": t, "alpha_score": s, "target_weight": w, "close": 100.0 + s * int(stamp[8:10]) / 10} for t, s, w in names]
    if spy is not None:
        ranked.append({"ticker": "SPY", "alpha_score": 0.0, "target_weight": 0.0, "close": spy})
    return {"date": stamp[:10], "timestamp_utc": stamp, "paper_account_equity": 100000.0, "ranked_list": ranked}


def fake_yf(closes):
    """Stand-in for yfinance: same column layout as a real one-ticker download."""
    def download(ticker, **kwargs):
        frame = pd.DataFrame({("Close", ticker): list(closes.values())}, index=pd.to_datetime(list(closes)))
        frame.columns = pd.MultiIndex.from_tuples(frame.columns)
        return frame
    return types.SimpleNamespace(download=download)


def run(records, yf):
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "cycles.jsonl"
        log.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
        out = io.StringIO()
        with mock.patch.dict(sys.modules, {"yfinance": yf}), \
                mock.patch.object(sys, "argv", ["live_report.py", str(log)]), \
                contextlib.redirect_stdout(out):
            runpy.run_path(str(SCRIPT), run_name="__main__")
        return out.getvalue()


OLD = record("2026-11-27T22:25:47+00:00", spy=700.0)
PREOPEN = record("2026-12-11T06:53:25+00:00")
PRICES = {"2026-11-27": 700.0, "2026-12-10": 714.0, "2026-12-11": 777.0}


class SpyComparisonTest(unittest.TestCase):
    def test_missing_spy_is_downloaded_using_previous_close_for_preopen_run(self):
        out = run([OLD, PREOPEN], fake_yf(PRICES))
        self.assertIn("SPY over the same periods: +2.0%", out)

    def test_run_after_the_open_uses_that_days_close(self):
        out = run([OLD, record("2026-12-11T17:00:00+00:00")], fake_yf(PRICES))
        self.assertIn("SPY over the same periods: +11.0%", out)
        self.assertIn("approximate", out)

    def test_download_failure_says_so_and_gives_no_partial_total(self):
        out = run([record("2026-11-13T22:00:00+00:00", spy=690.0), OLD, PREOPEN], None)
        self.assertIn("SPY over the same periods: not available", out)
        self.assertIn("yfinance", out)

    def test_stale_download_is_not_used(self):
        out = run([OLD, PREOPEN], fake_yf({"2026-11-27": 700.0}))
        self.assertIn("SPY over the same periods: not available", out)

    def test_download_that_disagrees_with_the_log_warns(self):
        out = run([OLD, PREOPEN], fake_yf({"2026-11-27": 650.0, "2026-12-10": 714.0}))
        self.assertIn("WARNING", out)

    def test_no_download_needed_when_log_has_spy(self):
        out = run([OLD, record("2026-12-11T22:00:00+00:00", spy=735.0)], None)
        self.assertIn("SPY over the same periods: +5.0%", out)


if __name__ == "__main__":
    unittest.main()
