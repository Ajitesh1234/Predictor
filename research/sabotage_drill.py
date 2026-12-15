"""
What does the live bot do when the price data is broken?

Runs the bot's own data, ranking and weighting code on made-up prices with
deliberate faults. No Alpaca client is created, no order can be sent, nothing is
downloaded and no log is written.

Run from the repo folder:   python research/sabotage_drill.py
"""
import contextlib
import io
import logging
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import production_trading_daemon as bot  # noqa: E402

REPORT = Path(__file__).resolve().parent / "sabotage_results.txt"
NAMES = ["SPY"] + [f"S{i:03d}" for i in range(99)]


class Momentum:
    """Stand-in model: likes stocks that rose. Enough to see which names get picked."""
    def predict(self, x):
        return x.iloc[:, 0].to_numpy()


def fake_market(fault):
    """Frames shaped like yfinance replies, with one fault applied."""
    end = pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    if fault == "old data":
        end -= pd.Timedelta(days=20)
    dates = pd.bdate_range(end=end, periods=420)
    rng = np.random.default_rng(0)
    frames = {}
    for i, name in enumerate(NAMES):
        close = 100 * np.exp(rng.normal(0, 0.015, len(dates)).cumsum())
        frames[name] = pd.DataFrame({"Close": close, "Volume": 2_000_000.0}, index=dates.rename("Date"))
        if fault == "5 stocks missing" and 1 <= i <= 5:
            del frames[name]
        if fault == "30 stocks missing" and 1 <= i <= 30:
            del frames[name]
        if fault == "SPY missing" and name == "SPY":
            del frames[name]
        if fault == "only 3 have the newest day" and i > 3:
            frames[name] = frames[name].iloc[:-1]
    if fault == "unadjusted 10-for-1 split":
        frames["S000"].iloc[-1, 0] /= 10
    if fault == "a price of zero":
        frames["S000"].iloc[-1, 0] = 0.0
    return frames


def run(fault, model=None):
    """('stopped', message) or ('traded', names scored, longs, shorts, was S000 kept, weight of S000)."""
    frames = fake_market(fault)

    def download(tickers, **kwargs):
        have = {t: frames[t] for t in tickers if t in frames}
        return pd.concat(have, axis=1) if have else pd.DataFrame()

    daemon = object.__new__(bot.QuantTradingDaemon)  # skips __init__, so no Alpaca connection
    daemon.tickers, daemon.model = list(NAMES), model or Momentum()
    daemon.feature_cols = list(bot.VALIDATED_FEATURE_COLUMNS)
    daemon.max_position_pct, daemon.long_only = 0.02, False
    logging.disable(logging.CRITICAL)
    try:
        with mock.patch.object(bot.yf, "download", download), mock.patch.object(bot.time, "sleep"), \
                contextlib.redirect_stdout(io.StringIO()):
            ranked = daemon.rank_universe(daemon._sync_fetch_feature_frame())
            ranked = ranked.drop(index=list(bot.NON_TRADABLE_TICKERS), errors="ignore")
            w = daemon.construct_target_weights(ranked)
            if (ranked["close"] <= 0).any():  # same check as execution_engine before any order
                raise RuntimeError("order step rejects a price of zero")
    except Exception as e:
        return ("stopped", f"{type(e).__name__}: {e}")
    finally:
        logging.disable(logging.NOTSET)
    return ("traded", len(ranked), int((w > 0).sum()), int((w < 0).sum()),
            "S000" in ranked.index, float(w.get("S000", 0.0)))


# fault -> what a careful bot should do
EXPECTED = {
    "no fault": "trade",
    "5 stocks missing": "trade",
    "30 stocks missing": "stop",
    "SPY missing": "stop",
    "old data": "stop",
    "only 3 have the newest day": "stop",
    "unadjusted 10-for-1 split": "leave S000 out",
    "a price of zero": "stop",
}


def judge(expected, result):
    if expected == "stop":
        return result[0] == "stopped"
    if result[0] == "stopped":
        return False
    return not result[4] if expected == "leave S000 out" else True


def main():
    import joblib
    model = joblib.load(ROOT / "models" / "best_model.pkl")  # the real model the bot trades with
    lines = ["Sabotage drill on the live bot's code (made-up prices, no orders possible).",
             "S000 is the stock given the bad price.",
             f"{'Fault':<29}{'should':<17}{'bot did':<44}{'result':>6}"]
    for fault, expected in EXPECTED.items():
        out = run(fault, model)
        if out[0] == "stopped":
            did = "stopped: " + out[1][:33]
        else:
            did = f"traded {out[1]} names, {out[2]} long {out[3]} short"
            if expected == "leave S000 out":
                did += f", S000 {out[5]:+.0%}" if out[4] else ", S000 out"
        lines.append(f"{fault:<29}{expected:<17}{did:<44}{'OK' if judge(expected, out) else 'WEAK':>6}")
    text = "\n".join(lines)
    print(text)
    REPORT.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {REPORT}")


if __name__ == "__main__":
    main()
