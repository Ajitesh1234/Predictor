"""
Reality check: the backtest buys at the same closing price the model has just read.
How much changes if the trade happens in the next session instead?

Same saved scores, same stocks picked, same 10-day holding and costs. Only the
entry and exit prices move. Nothing is retrained and no new strategy is chosen,
so there is no pass rule. It does NOT touch the live system.

Every one of the 10 possible start days is run and averaged.

Needs data/oos_predictions.parquet, data/features_dataset.parquet and
data/sectors.csv. Run from the repo folder:   python research/trade_delay.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import cost_longonly as cl  # noqa: E402
import neutral_research as nr  # noqa: E402

REPORT = Path(__file__).resolve().parent / "delay_results.txt"
VARIANTS = {"at_signal": "Signal close (backtest)", "next_open": "Next day's open",
            "next_close": "Next day's close"}


def entry_returns(px):
    """10-day return for each way of entering, per stock."""
    px = px.sort_values(["ticker", "date"]).copy()
    g = px.groupby("ticker")
    px["at_signal"] = g["close"].shift(-nr.HORIZON) / px["close"] - 1
    for name, col in (("next_open", "open"), ("next_close", "close")):
        px[name] = g[col].shift(-(nr.HORIZON + 1)) / g[col].shift(-1) - 1
    return px[["date", "ticker"] + list(VARIANTS)]


def aligned(saved, recomputed):
    """Do the price file and the saved predictions come from the same data?"""
    return bool((np.abs(saved - recomputed) < 0.002).mean() >= 0.99)


def main():
    df, spy_fwd = nr.load_inputs()
    px = pd.read_parquet(nr.ROOT / "data" / "features_dataset.parquet",
                         columns=["date", "ticker", "open", "close"])
    for f in (df, px):
        f["date"] = pd.to_datetime(f["date"]).astype("datetime64[ns]")
    df = df.merge(entry_returns(px), on=["date", "ticker"], how="left")
    both = df.dropna(subset=["actual_forward_return", "at_signal"])
    if not aligned(both["actual_forward_return"], both["at_signal"]):
        raise SystemExit("Stopped: prices do not match the saved predictions. Re-run Pipeline.py, "
                         "features.py and train_model.py together, or send this message.")
    df = df.dropna(subset=list(VARIANTS))

    dates = np.sort(df["date"].unique())
    results = {}
    for name in VARIANTS:
        print(f"Testing: {VARIANTS[name]}...")
        data = df.assign(actual_forward_return=df[name])
        groups = dict(tuple(data.groupby("date")))
        runs = []
        for k in range(nr.HORIZON):
            rets = cl.run_book(data, dates[k::nr.HORIZON], "long_short", None, nr.COST_BPS)[0].dropna()
            curve = (1 + rets).cumprod()
            yearly = curve.iloc[-1] ** (nr.PERIODS_PER_YEAR / len(rets)) - 1
            vol = rets.std() * np.sqrt(nr.PERIODS_PER_YEAR)
            runs.append((rets.mean() / rets.std() * np.sqrt(nr.PERIODS_PER_YEAR), yearly / vol, yearly,
                         (curve / curve.cummax() - 1).min()))
        ic = np.mean([g["predicted_score"].rank().corr(g[name].rank()) for g in groups.values() if len(g) >= 50])
        results[name] = (ic, *np.mean(runs, axis=0))

    lines = [f"When the trade happens (long/short book, {nr.COST_BPS} bps, average of {nr.HORIZON} start days).",
             f"{'Entry':<26}{'rank IC':>8}{'Sharpe':>8}{'(standard)':>11}{'return/yr':>11}{'max drawdown':>14}"]
    for name, (ic, standard, reported, yearly, drop) in results.items():
        lines.append(f"{VARIANTS[name]:<26}{ic:>8.4f}{reported:>8.2f}{standard:>11.2f}{yearly:>11.1%}{drop:>14.1%}")
    lines.append("EXPLORATORY ONLY: reused period, survivorship bias, no borrow fees.")
    text = "\n".join(lines)
    print("\n" + text)
    REPORT.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {REPORT}")


if __name__ == "__main__":
    main()
