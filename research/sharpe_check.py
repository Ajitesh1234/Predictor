"""
How different are the reported Sharpe ratios from the standard definition?

This project reports  compound yearly return / yearly volatility.
The standard Sharpe is  average period return (minus cash interest) / its spread,
scaled to a year. This script prints both, side by side, for the books in test 3.
It changes nothing and does NOT touch the live system.

Cash interest (3-month US Treasury bill, from Yahoo) is subtracted only for books
that need money invested: long only, SPY and all stocks. The long/short and
hedged books are about equal long and short, so nothing is subtracted from them.

Run from the repo folder:   python research/sharpe_check.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import cost_longonly as cl  # noqa: E402
import neutral_research as nr  # noqa: E402

REPORT = Path(__file__).resolve().parent / "sharpe_results.txt"
NEEDS_CASH = {"long_only", "SPY", "all stocks equal"}


def standard_sharpe(rets, cash=None):
    r = rets.dropna()
    if cash is not None:
        r = r - cash.reindex(r.index)
    return r.mean() / r.std(ddof=1) * np.sqrt(nr.PERIODS_PER_YEAR)


def cash_per_period(rates, dates):
    """Interest earned over one 10-day period, from yearly rates in percent."""
    if rates.empty:
        return None
    latest = rates.sort_index().reindex(pd.DatetimeIndex(dates), method="ffill")
    return latest / 100 / nr.PERIODS_PER_YEAR


def treasury_rates():
    try:
        import yfinance as yf
        close = yf.download("^IRX", start="2015-01-01", progress=False)["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = close.dropna()
        if close.index.tz is not None:
            close.index = close.index.tz_localize(None)
        return close
    except Exception as e:
        print(f"Could not get Treasury rates: {type(e).__name__}: {e}")
        return pd.Series(dtype=float)


def main():
    df, spy_fwd = nr.load_inputs()
    dates = np.sort(df["date"].unique())[::nr.HORIZON]
    spy = spy_fwd.reindex(dates)
    universe = df[df["date"].isin(dates)].groupby("date")["actual_forward_return"].mean().reindex(dates)
    books = [(b, cl.run_book(df, dates, b, spy, nr.COST_BPS)[0]) for b in cl.BOOKS]
    books += [("SPY", spy), ("all stocks equal", universe)]
    cash = cash_per_period(treasury_rates(), dates)

    lines = [f"Sharpe two ways, {nr.COST_BPS} bps cost (benchmarks have no cost).",
             f"{'Book':<18}{'reported':>10}{'standard':>10}"]
    for name, rets in books:
        reported = nr.summarize(rets, spy)["sharpe"]
        if name in NEEDS_CASH and cash is None:
            standard = "n/a"
        else:
            standard = f"{standard_sharpe(rets, cash if name in NEEDS_CASH else None):.2f}"
        lines.append(f"{name:<18}{reported:>10.2f}{standard:>10}")
    if cash is not None:
        lines.append(f"Average cash interest subtracted: {cash.mean() * nr.PERIODS_PER_YEAR:.1%} a year.")
    text = "\n".join(lines)
    print("\n" + text)
    REPORT.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {REPORT}")


if __name__ == "__main__":
    main()
