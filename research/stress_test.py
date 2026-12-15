"""
How did the strategy behave in the hardest market periods?

Uses the saved out-of-sample scores (each made by a model trained only on earlier
data) and daily prices, so falls inside a 10-day holding period are visible.
Averaged over all 10 possible start days. Nothing is retrained or tuned, and it
does NOT touch the live system.

The periods were fixed from well-known market history before any result.
The 2025 sell-off is left out: it lies in the holdout, which was to be used once.

Needs the same data files as neutral_research.py. Run from the repo folder:
    python research/stress_test.py

LIMITS: survivorship bias flatters crisis periods most (failed companies are
missing). A few episodes are far too few to prove anything.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import cost_longonly as cl  # noqa: E402
import neutral_research as nr  # noqa: E402

REPORT = Path(__file__).resolve().parent / "stress_results.txt"
PERIODS = [("Late-2018 sell-off", "2018-09-20", "2018-12-24"),
           ("COVID crash", "2020-02-19", "2020-03-23"),
           ("COVID rebound", "2020-03-23", "2020-08-31"),
           ("Vaccine rotation", "2020-11-06", "2021-03-31"),
           ("2022 bear market", "2022-01-03", "2022-10-12")]


def daily_book(picks, daily, cost_bps):
    """Daily returns of weights chosen on each rebalance date, earned from the next day."""
    out, held = [], pd.Series(dtype=float)
    dates = sorted(picks)
    for i, d in enumerate(dates):
        w = picks[d]
        start = daily.index.get_loc(d) + 1
        stop = daily.index.get_loc(dates[i + 1]) + 1 if i + 1 < len(dates) else start + nr.HORIZON
        block = daily.iloc[start:stop].reindex(columns=w.index).fillna(0.0)
        if block.empty:
            continue
        ret = pd.Series(block.to_numpy() @ w.to_numpy(), index=block.index)
        names = w.index.union(held.index)
        ret.iloc[0] -= (w.reindex(names, fill_value=0) - held.reindex(names, fill_value=0)).abs().sum() * cost_bps / 10_000
        held = w
        out.append(ret)
    return pd.concat(out)


def window_stats(rets, start, end):
    """(return, worst fall) over the window, or None if the data does not cover it."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if rets.index[0] > start + pd.Timedelta(days=5) or rets.index[-1] < end:
        return None
    part = rets[(rets.index > start) & (rets.index <= end)]
    curve = np.concatenate([[1.0], (1 + part).cumprod().to_numpy()])
    return curve[-1] - 1, (curve / np.maximum.accumulate(curve) - 1).min()


def main():
    df, _ = nr.load_inputs()
    px = pd.read_parquet(nr.ROOT / "data" / "features_dataset.parquet", columns=["date", "ticker", "close"])
    for f in (df, px):
        f["date"] = pd.to_datetime(f["date"]).astype("datetime64[ns]")
    wide = px.pivot_table(index="date", columns="ticker", values="close")
    daily = wide.pct_change(fill_method=None)

    ahead = (wide.shift(-nr.HORIZON) / wide - 1).stack().rename("check")
    both = df.join(ahead, on=["date", "ticker"]).dropna(subset=["check", "actual_forward_return"])
    if (np.abs(both["check"] - both["actual_forward_return"]) < 0.002).mean() < 0.98:
        raise SystemExit("Stopped: prices do not match the saved predictions. Send this message.")

    groups = {d: g for d, g in df.groupby("date") if len(g) >= 50}
    dates = sorted(groups)
    books = {"long/short (live)": [], "long only": [], "all stocks equal": [], "SPY": []}
    spy = daily["SPY"].fillna(0.0)
    for k in range(nr.HORIZON):
        print(f"Start day {k + 1}/{nr.HORIZON}...")
        chosen = dates[k::nr.HORIZON]
        ls = daily_book({d: cl.book_weights(groups[d], "long_short") for d in chosen}, daily, nr.COST_BPS)
        books["long/short (live)"].append(ls)
        books["long only"].append(
            daily_book({d: cl.book_weights(groups[d], "long_only") for d in chosen}, daily, nr.COST_BPS))
        books["all stocks equal"].append(daily_book(
            {d: pd.Series(1 / len(groups[d]), index=groups[d]["ticker"].to_numpy()) for d in chosen}, daily, 0))
        books["SPY"].append(spy.reindex(ls.index))

    lines = [f"Hardest periods: return, with the worst fall inside the period in brackets ({nr.COST_BPS} bps).",
             f"{'Period':<20}" + "".join(f"{n:>20}" for n in books)]
    for label, start, end in PERIODS:
        row = f"{label:<20}"
        for runs in books.values():
            got = [s for s in (window_stats(r, start, end) for r in runs) if s is not None]
            if len(got) < len(runs):
                row += f"{'not covered':>20}"
            else:
                total, worst = np.mean(got, axis=0)
                row += f"{f'{total:+.1%} ({worst:.1%})':>20}"
        lines.append(row)
    lines += [f"Scores available: {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}.",
              "EXPLORATORY ONLY: survivorship bias, no borrow fees, few episodes."]
    text = "\n".join(lines)
    print("\n" + text)
    REPORT.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {REPORT}")


if __name__ == "__main__":
    main()
