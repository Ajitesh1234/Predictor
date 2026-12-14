"""
Does the live bot compute its inputs the way the model was trained?

Training used finished daily closing prices and left out thinly traded stocks
before ranking. This script rebuilds each past rebalance from finished closes and
compares the result with what the bot actually logged.

Rebalances that ran while the market was shut are the control: they should match
closely. A lower match for runs during market hours shows the effect of using an
unfinished day's price.

Read-only: it never contacts Alpaca and changes neither the model nor the logs.
Run from the repo folder:   python research/live_check.py
(downloads the latest log from GitHub and prices from Yahoo)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import features as ft  # noqa: E402  (the same functions the live bot calls)
import shadow_forward as sf  # noqa: E402

REPORT = Path(__file__).resolve().parent / "live_check_results.txt"
MIN_DOLLAR_VOLUME = 5_000_000  # the training filter in features.py


def timing(rec):
    """(ran during market hours, last finished day, day of the run) in New York time."""
    t = pd.Timestamp(rec["timestamp_utc"]).tz_convert("America/New_York")
    minutes = t.hour * 60 + t.minute
    today = t.tz_localize(None).normalize()
    during = t.weekday() < 5 and 570 <= minutes < 960
    finished = today if not during and minutes >= 960 else today - pd.Timedelta(days=1)
    return during, finished, today


def replay(prices, day, model, liquidity=False):
    """Scores the bot would give using two years of finished prices up to `day`."""
    px = prices[(prices["date"] <= day) & (prices["date"] > day - pd.DateOffset(years=2))]
    df = ft.compute_momentum_features(px)
    df = ft.compute_volatility_features(df)
    df = ft.compute_rolling_beta(df, benchmark_ticker="SPY")
    df = ft.compute_technical_features(df)
    df = ft.compute_liquidity_filter(df)
    if liquidity:
        df = df[df["adtv_20d"] >= MIN_DOLLAR_VOLUME]
    df = ft.cross_sectional_rank(df, ft.FEATURE_COLUMNS)
    columns = [f"{c}_cs" for c in ft.FEATURE_COLUMNS]
    latest = df[df["date"] == df["date"].max()].dropna(subset=columns + ["close"])
    scores = pd.Series(model.predict(latest[columns]), index=latest["ticker"].to_numpy())
    return scores.drop("SPY", errors="ignore")


def match(logged, rebuilt):
    """Order agreement, and share of the logged buy and short lists also picked in the rebuild."""
    common = logged.index.intersection(rebuilt.index)
    a, b = logged[common], rebuilt[common]
    k = int(np.ceil(len(common) * 0.10))
    return {"order": a.rank().corr(b.rank()),
            "top": len(set(a.nlargest(k).index) & set(b.nlargest(k).index)) / k,
            "bottom": len(set(a.nsmallest(k).index) & set(b.nsmallest(k).index)) / k}


def download(tickers, start):
    import yfinance as yf
    frames = []
    for i in range(0, len(tickers), 50):
        batch = tickers[i:i + 50]
        data = yf.download(batch, start=start, auto_adjust=True, group_by="ticker", progress=False)
        for t in batch:
            if t in data.columns.get_level_values(0):
                one = data[t].dropna(subset=["Close"])
                dates = one.index.tz_localize(None) if one.index.tz is not None else one.index
                frames.append(pd.DataFrame({"date": dates, "ticker": t, "close": one["Close"].values,
                                            "volume": one["Volume"].values}))
        print(f"  prices {min(i + 50, len(tickers))}/{len(tickers)}", flush=True)
    out = pd.concat(frames, ignore_index=True)
    if out["ticker"].nunique() < 0.9 * len(tickers) or "SPY" not in set(out["ticker"]):
        raise SystemExit("Too few prices came back from Yahoo. Try again later.")
    return out


def main():
    import joblib

    records = sf.load(sys.argv[1] if len(sys.argv) > 1 else None)
    model = joblib.load(ROOT / "models" / "best_model.pkl")
    tickers = (ROOT / "data" / "universe.txt").read_text().split()
    first = timing(records[0])[1] - pd.DateOffset(years=2, months=1)
    prices = download(tickers, first.strftime("%Y-%m-%d"))

    lines = ["Live log compared with a rebuild from finished closing prices.",
             "top/bottom = share of the bot's buy/short list that the rebuild also picks.",
             f"{'rebalance':<12}{'ran':<16}{'order':>7}{'top':>6}{'bottom':>8}{'thin stocks':>13}"]
    groups = {True: [], False: []}
    for rec in records:
        during, finished, _ = timing(rec)
        logged = pd.Series({x["ticker"]: x["alpha_score"] for x in rec["ranked_list"]}).drop("SPY", errors="ignore")
        rebuilt = replay(prices, finished, model)
        out = match(logged, rebuilt)
        thin = len(rebuilt) - len(replay(prices, finished, model, liquidity=True))
        groups[during].append(out)
        lines.append(f"{rec['date']:<12}{'market open' if during else 'market shut':<16}"
                     f"{out['order']:>7.2f}{out['top']:>6.0%}{out['bottom']:>8.0%}{thin:>13}")
        print(f"  checked {rec['date']}", flush=True)
    lines.append("")
    for during, name in ((False, "Market shut (control)"), (True, "Market open")):
        if groups[during]:
            mean = pd.DataFrame(groups[during]).mean()
            lines.append(f"{name:<23}{len(groups[during])} runs: order {mean['order']:.2f}, "
                         f"top {mean['top']:.0%}, bottom {mean['bottom']:.0%}")
    text = "\n".join(lines)
    print("\n" + text)
    REPORT.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {REPORT}")


if __name__ == "__main__":
    main()
