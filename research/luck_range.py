"""
How much of the backtest Sharpe could be luck?

The past periods are reshuffled thousands of times, in blocks of about three
months so that good and bad spells stay together, and the Sharpe is recalculated
each time. The middle 95% of the results is the "luck range". Same method and
same resamples for every book, averaged over all 10 start days.

It changes nothing and does NOT touch the live system. Needs the same data files
as neutral_research.py. Run from the repo folder:  python research/luck_range.py

LIMITS: the range only covers luck within this history. It cannot fix survivorship
bias, the reuse of the period, or a market that behaves differently in future.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import cost_longonly as cl  # noqa: E402
import neutral_research as nr  # noqa: E402

REPORT = Path(__file__).resolve().parent / "luck_results.txt"
BLOCK, DRAWS, SEED = 6, 5000, 42


def sharpe(samples):
    """Compound yearly return / yearly volatility, one value per row."""
    yearly = np.prod(1 + samples, axis=1) ** (nr.PERIODS_PER_YEAR / samples.shape[1]) - 1
    return yearly / (samples.std(axis=1, ddof=1) * np.sqrt(nr.PERIODS_PER_YEAR))


def block_indices(n, block, draws, seed):
    """Row numbers for each resample: random blocks of neighbouring periods."""
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(draws, int(np.ceil(n / block))))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]


def compare(books, benches):
    """Average over start days: Sharpe, its range, chance below zero and ahead of the benchmark."""
    rows = []
    for book, bench in zip(books, benches):
        both = pd.concat([book, bench], axis=1).dropna().to_numpy()
        idx = block_indices(len(both), BLOCK, DRAWS, SEED)
        s, b = sharpe(both[:, 0][idx]), sharpe(both[:, 1][idx])
        rows.append((sharpe(both[:, 0][None, :])[0], np.percentile(s, 2.5), np.percentile(s, 97.5),
                     (s <= 0).mean(), (s > b).mean()))
    return dict(zip(("sharpe", "low", "high", "below_zero", "ahead"), np.mean(rows, axis=0).tolist()))


def main():
    df, spy_fwd = nr.load_inputs()
    all_dates = np.sort(df["date"].unique())
    books = {"long/short (live)": [], "long only": [], "SPY": [], "all stocks equal": []}
    for k in range(nr.HORIZON):
        print(f"Start day {k + 1}/{nr.HORIZON}...")
        dates = all_dates[k::nr.HORIZON]
        books["long/short (live)"].append(cl.run_book(df, dates, "long_short", None, nr.COST_BPS)[0])
        books["long only"].append(cl.run_book(df, dates, "long_only", None, nr.COST_BPS)[0])
        books["SPY"].append(spy_fwd.reindex(dates))
        books["all stocks equal"].append(
            df[df["date"].isin(dates)].groupby("date")["actual_forward_return"].mean().reindex(dates))

    lines = [f"Luck range for the Sharpe ratio ({nr.COST_BPS} bps; benchmarks have no cost).",
             f"{'Book':<19}{'Sharpe':>7}{'95% range':>18}{'chance <= 0':>13}{'beats SPY':>11}"]
    for name, runs in books.items():
        out = compare(runs, books["SPY"])
        spread = f"{out['low']:.2f} to {out['high']:.2f}"
        ahead = "-" if name == "SPY" else f"{out['ahead']:.0%}"
        lines.append(f"{name:<19}{out['sharpe']:>7.2f}{spread:>18}{out['below_zero']:>13.0%}{ahead:>11}")
    lines += [f"'beats SPY' = share of {DRAWS:,} reshuffles in which the book's Sharpe was higher than SPY's.",
              "EXPLORATORY ONLY: reused period, survivorship bias, no borrow fees."]
    text = "\n".join(lines)
    print("\n" + text)
    REPORT.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {REPORT}")


if __name__ == "__main__":
    main()
