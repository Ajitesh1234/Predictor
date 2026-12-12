"""
EXPLORATORY research: is it better to rebalance every 20 trading days than every 10?

Same saved model scores and same long/short book. Only the holding period changes,
so nothing is retrained. It does NOT touch the live system.

Results depend on which day you happen to start, so every one of the 20 possible
start days is run and averaged.

Pass rule, fixed before any result (at 10 bps cost), ALL of:
  the average Sharpe is higher with 20 days, it is higher on at least 16 of the 20
  start days, and the typical (median) t-statistic of the return gain is 2.5 or more.

Needs data/oos_predictions.parquet and data/features_dataset.parquet.
Run from the repo folder:   python research/holding_period.py

LIMITS: past period already inspected many times, survivorship bias, price drift
inside a holding period is ignored, no short-borrow fees.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import cost_longonly as cl  # noqa: E402  (same book and cost rules)
from cv_splitter import build_forward_return_labels  # noqa: E402

REPORT = Path(__file__).resolve().parent / "holding_results.txt"
COSTS_BPS = (0, 10, 30)
PERIODS_PER_YEAR = 252 / 20


def book_return(group, held, cost_bps, column):
    """Net return of one rebalance, and the new holdings."""
    w = cl.book_weights(group, "long_short")
    names = w.index.union(held.index)
    traded = (w.reindex(names, fill_value=0) - held.reindex(names, fill_value=0)).abs().sum()
    gross = (w * group.set_index("ticker")[column].reindex(w.index)).sum(min_count=len(w))
    return gross - traded * cost_bps / 10_000, w


def compare(df, offset, cost_bps, groups=None):
    """Net returns of both books over the same back-to-back 20-day periods."""
    groups = groups or dict(tuple(df.groupby("date")))
    dates = sorted(groups)
    held10 = held20 = pd.Series(dtype=float)
    rows = {}
    for i in range(offset, len(dates) - 10, 20):
        first, second = groups[dates[i]], groups[dates[i + 10]]
        a, held10 = book_return(first, held10, cost_bps, "actual_forward_return")
        b, held10 = book_return(second, held10, cost_bps, "actual_forward_return")
        c, held20 = book_return(first, held20, cost_bps, "forward_20")
        rows[dates[i]] = ((1 + a) * (1 + b) - 1, c)
    return pd.DataFrame.from_dict(rows, orient="index", columns=["hold10", "hold20"]).dropna()


def stats(r):
    yearly = (1 + r).prod() ** (PERIODS_PER_YEAR / len(r)) - 1
    vol = r.std() * np.sqrt(PERIODS_PER_YEAR)
    curve = (1 + r).cumprod()
    return yearly / vol, yearly, (curve / curve.cummax() - 1).min()


def passes(sharpe10, sharpe20, starts_better, median_t):
    return bool(sharpe20 > sharpe10 and starts_better >= 16 and median_t >= 2.5)


def main():
    oos = pd.read_parquet(ROOT / "data" / "oos_predictions.parquet")
    feats = pd.read_parquet(ROOT / "data" / "features_dataset.parquet", columns=["date", "ticker", "close"])
    for f in (oos, feats):
        f["date"] = pd.to_datetime(f["date"]).astype("datetime64[ns]")
    fwd = build_forward_return_labels(feats, price_col="close", horizon_days=20)
    fwd = fwd[["date", "ticker", "actual_forward_return"]].rename(columns={"actual_forward_return": "forward_20"})
    df = oos.merge(fwd, on=["date", "ticker"], how="left")
    df = df[df.groupby("date")["ticker"].transform("size") >= 50]
    groups = dict(tuple(df.groupby("date")))

    lines = ["Rebalance every 10 days vs every 20 days (long/short book, average of 20 start days).",
             f"{'cost':<8}{'hold':<6}{'Sharpe':>8}{'return/yr':>11}{'max drawdown':>14}"]
    base = {}
    for cost in COSTS_BPS:
        print(f"Testing at {cost} bps...")
        runs = [compare(df, k, cost, groups) for k in range(20)]
        for name, days in (("hold10", 10), ("hold20", 20)):
            sharpe, yearly, drop = np.mean([stats(r[name]) for r in runs], axis=0)
            lines.append(f"{str(cost) + ' bps':<8}{days:<6}{sharpe:>8.2f}{yearly:>11.1%}{drop:>14.1%}")
            base[(cost, days)] = sharpe
        if cost == 10:
            gains = [r["hold20"] - r["hold10"] for r in runs]
            ts = [g.mean() / (g.std(ddof=1) / np.sqrt(len(g))) for g in gains]
            better = sum(stats(r["hold20"])[0] > stats(r["hold10"])[0] for r in runs)
            periods = len(runs[0])

    median_t = float(np.median(ts))
    lines += ["", f"At 10 bps: 20 days had the higher Sharpe on {better} of 20 start days.",
              f"Return gain t-statistic: median {median_t:+.2f}, range {min(ts):+.2f} to {max(ts):+.2f} "
              f"({periods} periods each).",
              "VERDICT (rule fixed beforehand): "
              + ("PASS - worth a paper forward test" if passes(base[(10, 10)], base[(10, 20)], better, median_t)
                 else "FAIL - 20 days is not shown to be better"),
              "EXPLORATORY ONLY: reused period, survivorship bias, no borrow fees."]
    text = "\n".join(lines)
    print("\n" + text)
    REPORT.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {REPORT}")


if __name__ == "__main__":
    main()
