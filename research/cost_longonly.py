"""
EXPLORATORY research: how much do trading costs matter, and would buying only the
top-ranked stocks have done better than the long/short book?

It does NOT retrain anything and does NOT touch the live system. It re-uses the
model's saved out-of-sample scores and the same 10-day timing as evaluate.py.

Books (capital weights), all fixed before any run:
  long_short      50% long the top decile, 50% short the bottom decile (live logic)
  long_only       100% long the top decile
  long_spy_hedge  50% long the top decile, 50% short SPY
Benchmarks, with no trading cost: SPY, and every stock in equal amounts.

Needs the same data files as neutral_research.py. Run from the repo folder:
    python research/cost_longonly.py

HONEST LIMITS: period already inspected, survivorship bias (which flatters long-only
books most), no short-borrow fees, no interest on cash. Never proof of future returns.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neutral_research as nr  # noqa: E402  (same data loading and statistics)

REPORT_PATH = Path(__file__).resolve().parent / "cost_results.txt"
COSTS_BPS = (0, 5, 10, 20, 30)
BOOKS = ("long_short", "long_only", "long_spy_hedge")


def book_weights(g, book):
    w = nr.w_baseline(g)  # top decile sums to +1, bottom decile to -1
    if book == "long_short":
        return 0.5 * w[w != 0]
    longs = w[w > 0]
    if book == "long_only":
        return longs
    return pd.concat([0.5 * longs, pd.Series({"SPY": -0.5})])


def run_book(df, dates, book, spy_period, cost_bps):
    """Return (net return per period, average fraction of capital traded per rebalance)."""
    rets, traded = [], []
    prev = pd.Series(dtype=float)
    for d in dates:
        g = df[df["date"] == d]
        if len(g) < 50:
            rets.append(np.nan)
            continue
        w = book_weights(g, book)
        ret = g.set_index("ticker")["actual_forward_return"]
        if "SPY" in w.index:
            ret = pd.concat([ret, pd.Series({"SPY": spy_period.loc[d]})])
        idx = w.index.union(prev.index)
        trade = float((w.reindex(idx, fill_value=0) - prev.reindex(idx, fill_value=0)).abs().sum())
        rets.append(float((w * ret.reindex(w.index)).sum(min_count=len(w))) - trade * cost_bps / 10_000)
        traded.append(trade)
        prev = w
    return pd.Series(rets, index=dates), float(np.mean(traded))


def versus(rets, bench):
    """Average yearly return above a benchmark, and its t-statistic."""
    d = (rets - bench).dropna()
    if d.std() == 0:  # a benchmark compared with itself
        return 0.0, np.nan
    return d.mean() * nr.PERIODS_PER_YEAR, d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))


def main():
    df, spy_fwd = nr.load_inputs()
    dates = np.sort(df["date"].unique())[::nr.HORIZON]
    spy = spy_fwd.reindex(dates)
    universe = df[df["date"].isin(dates)].groupby("date")["actual_forward_return"].mean().reindex(dates)

    check = run_book(df, dates, "long_short", spy, nr.COST_BPS)[0]
    ref = nr.run_variant(df, dates, nr.w_baseline, False)[0]
    ok = np.allclose(check, ref, equal_nan=True)
    lines = [f"Cross-check vs neutral_research baseline: {'MATCH' if ok else 'MISMATCH - do not trust the results below'}",
             "", "SHARPE (yearly return) by one-way trading cost. 1 bps = 0.01%.",
             f"{'Book':<18}" + "".join(f"{str(c) + ' bps':>16}" for c in COSTS_BPS) + f"{'Traded':>9}"]
    at_base = {}
    for book in BOOKS:
        row = f"{book:<18}"
        for c in COSTS_BPS:
            rets, traded = run_book(df, dates, book, spy, c)
            m = nr.summarize(rets, spy)
            row += f"{m['sharpe']:>7.2f} ({m['ann_return']:>+6.1%})"
            if c == nr.COST_BPS:
                at_base[book] = (rets, m)
        lines.append(row + f"{traded:>9.0%}")

    lines += ["", f"RISK AND SKILL at {nr.COST_BPS} bps",
              f"{'Book':<18}{'Sharpe':>7}{'AnnRet':>8}{'Vol':>7}{'MaxDD':>8}{'Beta':>6}{'AlphaT':>7}{'vs SPY/yr (t)':>16}{'vs all stocks/yr (t)':>22}"]
    bench = [("SPY (benchmark)", spy), ("all stocks equal", universe)]
    for name, rets in [(b, at_base[b][0]) for b in BOOKS] + bench:
        m = nr.summarize(rets, spy)
        a, at = versus(rets, spy)
        u, ut = versus(rets, universe)
        alpha_t = "-" if name == "SPY (benchmark)" else f"{m['alpha_t']:.2f}"
        vs_spy = "-" if name == "SPY (benchmark)" else f"{a:+.1%} ({at:+.2f})"
        vs_all = "-" if name == "all stocks equal" else f"{u:+.1%} ({ut:+.2f})"
        lines.append(f"{name:<18}{m['sharpe']:>7.2f}{m['ann_return']:>8.1%}{m['ann_vol']:>7.1%}{m['max_drawdown']:>8.1%}"
                     f"{m['beta']:>6.2f}{alpha_t:>7}{vs_spy:>16}{vs_all:>22}")

    lines += ["", f"Periods: {int(check.notna().sum())} non-overlapping 10-day periods.",
              "Traded = average share of capital bought plus sold at each rebalance.",
              "A t-statistic under about 2 is not significant.",
              "EXPLORATORY ONLY: reused period, survivorship bias, no borrow fees."]
    text = "\n".join(lines)
    print("\n" + text)
    REPORT_PATH.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {REPORT_PATH}")


if __name__ == "__main__":
    main()
