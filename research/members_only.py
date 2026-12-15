"""
How much of the backtest comes from knowing which companies would join the S&P 500?

The stock list is today's index, so the backtest could buy a company years before
it was big enough to be included. Here a stock counts only from the day it joined.

Two versions: the saved scores restricted to members, and the model retrained on
members only (ranks recomputed, same walk-forward). Averaged over all 10 start
days. It does NOT touch the live system, the saved model or saved predictions.

Needs the data files of neutral_research.py and research/sp500_join_dates.csv.
Run from the repo folder:   python research/members_only.py

LIMITS: this fixes only half of survivorship bias. Companies that have since left
the index are mostly still missing, which keeps the result too generous.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import cost_longonly as cl  # noqa: E402
import fundamentals_test as ft  # noqa: E402  (same training as before)
import neutral_research as nr  # noqa: E402
from features import cross_sectional_rank  # noqa: E402

HERE = Path(__file__).resolve().parent
REPORT = HERE / "members_results.txt"
STEP = 10


def join_dates():
    table = pd.read_csv(HERE / "sp500_join_dates.csv", comment="#", parse_dates=["date_added"])
    return table.set_index("ticker")["date_added"]


def is_member(df, joined):
    """True from the day a stock joined the index. Unknown names are never members."""
    return df["date"] >= df["ticker"].map(joined)


def restrict_for_training(df, joined):
    """Members (and SPY, as before), with inputs and labels ranked among them."""
    out = df[is_member(df, joined) | (df["ticker"] == "SPY")].copy()
    out = cross_sectional_rank(out, ft.FEATURE_COLUMNS)
    out["label_rank"] = out.groupby("date")["actual_forward_return"].rank(pct=True)
    return out


def measures(pred):
    """Ranking accuracy and yearly returns, averaged over all start days."""
    groups = {d: g for d, g in pred.groupby("date") if len(g) >= 50}
    dates = np.array(sorted(groups))
    ic = np.mean([g["predicted_score"].rank().corr(g["actual_forward_return"].rank()) for g in groups.values()])
    every = pd.Series({d: g["actual_forward_return"].mean() for d, g in groups.items()})

    def yearly(r):
        return (1 + r).prod() ** (nr.PERIODS_PER_YEAR / len(r)) - 1

    # tied scores would leave a decile empty: break ties by order (no effect on distinct scores)
    pred = pred.assign(predicted_score=pred.groupby("date")["predicted_score"].rank(method="first"))
    runs = []
    for k in range(STEP):
        chosen = dates[k::STEP]
        ls = cl.run_book(pred, chosen, "long_short", None, nr.COST_BPS)[0].dropna()
        lo = cl.run_book(pred, chosen, "long_only", None, nr.COST_BPS)[0].dropna()
        runs.append((yearly(ls) / (ls.std() * np.sqrt(nr.PERIODS_PER_YEAR)), yearly(ls), yearly(lo),
                     yearly(every.reindex(chosen))))
    sharpe, ls_return, lo_return, all_return = np.mean(runs, axis=0)
    return {"ic": ic, "sharpe": sharpe, "ls_return": ls_return, "lo_return": lo_return,
            "all_return": all_return, "stocks": np.mean([len(g) for g in groups.values()])}


def main():
    joined = join_dates()
    saved, _ = nr.load_inputs()
    saved["date"] = pd.to_datetime(saved["date"]).astype("datetime64[ns]")
    keys = saved[["date", "ticker"]]

    df = pd.read_parquet(nr.ROOT / "data" / "features_dataset.parquet")
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df = ft.build_forward_return_labels(df, price_col="close", horizon_days=10)
    columns = [f"{c}_cs" for c in ft.FEATURE_COLUMNS]
    needed = ["actual_forward_return", "label_rank"] + columns
    order = ["date", "ticker"]

    cases = [("Today's list, saved scores", saved),
             ("Members only, saved scores", saved[is_member(saved, joined)])]
    for label, data in (("Today's list, retrained", df),
                        ("Members only, retrained", restrict_for_training(df, joined))):
        print(f"Training: {label} (a few minutes)...")
        data = data.dropna(subset=needed).sort_values(order).reset_index(drop=True)
        cases.append((label, ft.walk_forward(data, columns).merge(keys, on=order)))

    lines = [f"Only stocks that were in the S&P 500 at the time ({nr.COST_BPS} bps, average of {STEP} start days).",
             f"{'Case':<28}{'stocks':>7}{'rank IC':>9}{'L/S Sharpe':>12}{'L/S a year':>12}"
             f"{'long only':>11}{'all stocks':>12}"]
    for label, pred in cases:
        print(f"Measuring: {label}...")
        m = measures(pred)
        lines.append(f"{label:<28}{m['stocks']:>7.0f}{m['ic']:>9.4f}{m['sharpe']:>12.2f}{m['ls_return']:>12.1%}"
                     f"{m['lo_return']:>11.1%}{m['all_return']:>12.1%}")
    missing = sorted(set(saved["ticker"]) - set(joined.index))
    lines += [f"Stocks without a join date (left out of 'members only'): {len(missing)} {' '.join(missing[:20])}",
              "Still generous: companies that left the index are mostly missing.",
              "EXPLORATORY ONLY: reused period, no borrow fees."]
    text = "\n".join(lines)
    print("\n" + text)
    REPORT.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {REPORT}")


if __name__ == "__main__":
    main()
