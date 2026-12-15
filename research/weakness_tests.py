"""
Three tests built to expose weaknesses, not to find a better backtest.

1. Monkey test: does the model pick better than 1,000 random portfolios of the
   same size? "Same-risk monkeys" must also pick as many high and low beta stocks
   as the model did, so a simple risk tilt cannot count as skill.
2. Remove the winners: how much of the result rests on a few stocks or sectors?
3. Shelf life: how long after the pick is the model's ranking still useful?

Uses the saved out-of-sample scores. Nothing is retrained, no setting is changed
and it does NOT touch the live system. Same data files as neutral_research.py.
Run from the repo folder:   python research/weakness_tests.py

LIMITS: survivorship bias, a period inspected many times, no borrow fees.
Removing stocks by their result uses hindsight: it shows dependence, not a rule.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import cost_longonly as cl  # noqa: E402
import neutral_research as nr  # noqa: E402

REPORT = Path(__file__).resolve().parent / "weakness_results.txt"
DRAWS, SEED, STEP = 1000, 42, 10


def usable(df):
    """Dates with enough stocks, in order."""
    return [(d, g.reset_index(drop=True)) for d, g in df.groupby("date") if len(g) >= 50]


def model_picks(g):
    w = nr.w_baseline(g).reindex(g["ticker"]).to_numpy()
    return np.flatnonzero(w > 0), np.flatnonzero(w < 0)


def random_picks(rng, draws, buckets, like):
    """Row numbers of random stocks: as many from each bucket as `like` has."""
    out = []
    for bucket, count in zip(*np.unique(buckets[like], return_counts=True)):
        pool = np.flatnonzero(buckets == bucket)
        keys = rng.random((draws, len(pool)))
        out.append(pool[np.argpartition(keys, count - 1, axis=1)[:, :count]])
    return np.concatenate(out, axis=1)


def sharpe(rets):
    """Yearly compound return / volatility for each row, averaged over start days."""
    out = []
    for k in range(STEP):
        r = rets[:, k::STEP]
        yearly = np.prod(1 + r, axis=1) ** (nr.PERIODS_PER_YEAR / r.shape[1]) - 1
        out.append(yearly / (r.std(axis=1, ddof=1) * np.sqrt(nr.PERIODS_PER_YEAR)))
    return np.mean(out, axis=0)


def monkey_test(df, draws=DRAWS):
    """Model against random portfolios, before trading costs."""
    rng = np.random.default_rng(SEED)
    model = {"long/short": [], "long only": []}
    monkeys = {(b, m): [] for b in model for m in ("any stock", "same risk")}
    for _, g in usable(df):
        ret = g["actual_forward_return"].to_numpy()
        longs, shorts = model_picks(g)
        model["long/short"].append(0.5 * (ret[longs].mean() - ret[shorts].mean()))
        model["long only"].append(ret[longs].mean())
        beta = g["rolling_beta"].rank(method="first").to_numpy()
        groups = {"any stock": np.zeros(len(g), int), "same risk": (5 * (beta - 1) // len(g)).astype(int)}
        for name, buckets in groups.items():
            up = ret[random_picks(rng, draws, buckets, longs)].mean(axis=1)
            down = ret[random_picks(rng, draws, buckets, shorts)].mean(axis=1)
            monkeys[("long/short", name)].append(0.5 * (up - down))
            monkeys[("long only", name)].append(up)
    out = {}
    for (book, kind), rows in monkeys.items():
        ours = sharpe(np.array(model[book])[None, :])[0]
        theirs = sharpe(np.array(rows).T)
        out[(book, kind)] = {"model": ours, "typical": np.median(theirs), "beats": float((ours > theirs).mean())}
    return out


def model_returns(df):
    """Gross return of each book on every usable date."""
    rows = {}
    for d, g in usable(df):
        ret = g["actual_forward_return"].to_numpy()
        longs, shorts = model_picks(g)
        rows[d] = {"long/short": 0.5 * (ret[longs].mean() - ret[shorts].mean()), "long only": ret[longs].mean()}
    return pd.DataFrame.from_dict(rows, orient="index")


def contributions(df):
    """Return each stock added to the long/short book, averaged over start days."""
    total = []
    for _, g in usable(df):
        w = 0.5 * nr.w_baseline(g)
        total.append(w * g.set_index("ticker")["actual_forward_return"].reindex(w.index))
    out = pd.concat(total)
    return out[out != 0].groupby(level=0).sum() / STEP


def average_book(df):
    """Long/short Sharpe after costs, averaged over start days."""
    dates = np.sort(df["date"].unique())
    out = []
    for k in range(STEP):
        rets = cl.run_book(df, dates[k::STEP], "long_short", None, nr.COST_BPS)[0].dropna()
        out.append(sharpe_one(rets))
    return float(np.mean(out))


def sharpe_one(rets):
    yearly = (1 + rets).prod() ** (nr.PERIODS_PER_YEAR / len(rets)) - 1
    return yearly / (rets.std() * np.sqrt(nr.PERIODS_PER_YEAR))


def shelf_life(scores, close, horizons=(1, 5, 10, 20, 60)):
    """How well today's ranking matches returns over the following h days."""
    rows = {}
    for h in horizons:
        ahead = (close.shift(-h) / close - 1).stack().rename("ahead").rename_axis(["date", "ticker"])
        m = scores.join(ahead, on=["date", "ticker"]).dropna(subset=["ahead"])
        ic, spread = {}, {}
        for d, g in m.groupby("date"):
            if len(g) < 50:
                continue
            ic[d] = g["predicted_score"].rank().corr(g["ahead"].rank())
            k = int(np.ceil(len(g) * 0.10))
            ordered = g.sort_values("predicted_score")["ahead"]
            spread[d] = ordered.iloc[-k:].mean() - ordered.iloc[:k].mean()
        ic, spread = pd.Series(ic), pd.Series(spread)
        ts = [s.mean() / (s.std() / np.sqrt(len(s))) for s in (ic.iloc[k::h] for k in range(min(h, 10))) if len(s) > 2]
        rows[h] = {"ic": ic.mean(), "t": np.median(ts), "spread": spread.mean(), "per10": spread.mean() * 10 / h}
    return pd.DataFrame.from_dict(rows, orient="index")


def main():
    df, _ = nr.load_inputs()
    px = pd.read_parquet(nr.ROOT / "data" / "features_dataset.parquet", columns=["date", "ticker", "close"])
    for f in (df, px):
        f["date"] = pd.to_datetime(f["date"]).astype("datetime64[ns]")

    print("1/3 Monkey test...")
    lines = ["1. MONKEY TEST (Sharpe before costs, 1,000 random portfolios)",
             f"{'Book':<12}{'monkeys':<12}{'model':>7}{'typical monkey':>16}{'model beats':>13}"]
    for (book, kind), r in monkey_test(df).items():
        lines.append(f"{book:<12}{kind:<12}{r['model']:>7.2f}{r['typical']:>16.2f}{r['beats']:>12.0%}")

    print("2/3 Removing the winners...")
    gain = contributions(df).sort_values(ascending=False)
    best, worst = list(gain.index[:10]), list(gain.index[-10:])
    lines += ["", f"2. REMOVE THE WINNERS (long/short, {nr.COST_BPS} bps)",
              f"Stocks that ever entered the book: {len(gain)}. Total gain added: {gain.sum():+.0%}; "
              f"the 10 best added {gain[best].sum():+.0%}, the 10 worst {gain[worst].sum():+.0%}.",
              "Best 10: " + " ".join(best), "Worst 10: " + " ".join(worst)]
    for name, drop in (("all stocks", []), ("without best 10", best), ("without worst 10", worst),
                       ("without both", best + worst)):
        lines.append(f"  Sharpe {name:<18}{average_book(df[~df['ticker'].isin(drop)]):>6.2f}")
    sector = df.drop_duplicates("ticker").set_index("ticker")["sector"]
    by_sector = gain.groupby(sector.reindex(gain.index)).sum().sort_values()
    lines.append("Gain by sector (sum of returns added): "
                 + ", ".join(f"{s} {v:+.0%}" for s, v in by_sector.items()))

    print("3/3 Shelf life...")
    close = px.pivot_table(index="date", columns="ticker", values="close")
    table = shelf_life(df[["date", "ticker", "predicted_score"]], close)
    lines += ["", "3. SHELF LIFE OF A PICK (all dates, before costs)",
              f"{'days ahead':>10}{'rank IC':>9}{'t':>7}{'top minus bottom':>18}{'per 10 days':>13}"]
    for h, r in table.iterrows():
        lines.append(f"{h:>10}{r['ic']:>9.4f}{r['t']:>7.2f}{r['spread']:>18.2%}{r['per10']:>13.2%}")
    lines += ["", "EXPLORATORY ONLY: survivorship bias, reused period, no borrow fees."]
    text = "\n".join(lines)
    print("\n" + text)
    REPORT.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {REPORT}")


if __name__ == "__main__":
    main()
