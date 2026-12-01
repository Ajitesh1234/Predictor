"""
EXPLORATORY research: would sector- and/or beta-neutral portfolio construction
make the existing model's results better?

It does NOT retrain anything and does NOT touch the live system. It re-uses the
model's saved out-of-sample scores (data/oos_predictions.parquet) and builds four
portfolios from the same scores, with the same costs and the same 10-day timing as
evaluate.py:

  1. Baseline        long top decile / short bottom decile (the live logic)
  2. Sector-neutral  top and bottom 10% inside each sector, equal sector weights
  3. Beta-hedged     baseline, short leg scaled so the book's beta to SPY is ~0
  4. Both            sector-neutral plus the beta hedge

Needs: data/oos_predictions.parquet, data/features_dataset.parquet,
data/sectors.csv (from research/fetch_sectors.py). Run from the repo folder:
    python research/neutral_research.py

HONEST LIMITS: this period was inspected many times already, sectors are today's
S&P 500 sectors, and costs are a flat 10 bps. A variant that "wins" here is only an
idea worth testing on future paper trading, never proof.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluate import backtest_long_short  # noqa: E402  (used only as a cross-check)

OOS_PATH = ROOT / "data" / "oos_predictions.parquet"
FEATURES_PATH = ROOT / "data" / "features_dataset.parquet"
SECTORS_PATH = ROOT / "data" / "sectors.csv"
REPORT_PATH = Path(__file__).resolve().parent / "neutral_results.txt"

HORIZON = 10
N_DECILES = 10
COST_BPS = 10
MIN_SECTOR_NAMES = 5
BETA_RATIO_LIMITS = (0.5, 2.0)   # cap on how much the short leg may be scaled
PERIODS_PER_YEAR = 252 / HORIZON


def load_inputs():
    for p in (OOS_PATH, FEATURES_PATH, SECTORS_PATH):
        if not p.exists():
            raise SystemExit(f"Missing {p}. Run the research pipeline / fetch_sectors.py first.")
    oos = pd.read_parquet(OOS_PATH)
    oos["date"] = pd.to_datetime(oos["date"])
    need = {"date", "ticker", "predicted_score", "actual_forward_return"}
    if not need.issubset(oos.columns):
        raise SystemExit(f"{OOS_PATH.name} is missing columns: {need - set(oos.columns)}")

    feats = pd.read_parquet(FEATURES_PATH, columns=["date", "ticker", "close", "rolling_beta"])
    feats["date"] = pd.to_datetime(feats["date"])

    spy = feats[feats["ticker"] == "SPY"].sort_values("date").set_index("date")["close"]
    if spy.empty:
        raise SystemExit("SPY not found in features_dataset.parquet (run patch_add_spy.py).")
    spy_fwd = spy.shift(-HORIZON) / spy - 1  # same definition as cv_splitter's labels

    sectors = pd.read_csv(SECTORS_PATH)
    df = (oos.merge(feats[["date", "ticker", "rolling_beta"]], on=["date", "ticker"], how="left")
             .merge(sectors, on="ticker", how="left"))
    df = df[df["ticker"] != "SPY"]
    n0 = len(df)
    df = df.dropna(subset=["sector", "rolling_beta"]).reset_index(drop=True)
    print(f"[+] {len(df):,} rows kept of {n0:,} (dropped rows with no sector or no beta); "
          f"{df['ticker'].nunique()} stocks, {df['date'].nunique():,} dates")
    return df, spy_fwd


# ---- portfolio construction: each returns signed weights, long leg sums to +1, short leg to -1 ----

def w_baseline(g):
    dec = pd.qcut(g["predicted_score"], N_DECILES, labels=False, duplicates="drop") + 1
    longs, shorts = g.loc[dec == N_DECILES, "ticker"], g.loc[dec == 1, "ticker"]
    w = pd.Series(0.0, index=g["ticker"].values)
    w[longs.values] = 1.0 / len(longs)
    w[shorts.values] = -1.0 / len(shorts)
    return w


def w_sector_neutral(g):
    w = pd.Series(0.0, index=g["ticker"].values)
    parts = []
    for _, gs in g.groupby("sector"):
        n = len(gs)
        if n < MIN_SECTOR_NAMES:
            continue
        k = max(1, int(round(n * 0.10)))
        ranked = gs.sort_values("predicted_score")
        parts.append((n, ranked["ticker"].iloc[-k:].values, ranked["ticker"].iloc[:k].values))
    total = sum(n for n, _, _ in parts)
    for n, longs, shorts in parts:
        w[longs] += (n / total) / len(longs)      # sector's share of the universe, long side
        w[shorts] -= (n / total) / len(shorts)    # identical share on the short side
    return w


def beta_hedge(w, beta):
    """Scale the short leg so weighted beta of longs == weighted beta of shorts."""
    longs, shorts = w[w > 0], w[w < 0]
    b_long = (longs * beta.reindex(longs.index)).sum() / longs.sum()
    b_short = (shorts * beta.reindex(shorts.index)).sum() / shorts.sum()
    ratio = 1.0 if b_short <= 0 else float(np.clip(b_long / b_short, *BETA_RATIO_LIMITS))
    w = w.copy()
    w[w < 0] *= ratio
    return w, ratio


VARIANTS = {
    "1 Baseline (live logic)": (w_baseline, False),
    "2 Sector-neutral": (w_sector_neutral, False),
    "3 Beta-hedged": (w_baseline, True),
    "4 Sector + beta neutral": (w_sector_neutral, True),
}


def run_variant(df, rebalance_dates, builder, hedge):
    rets, ratios, turnovers = [], [], []
    prev = pd.Series(dtype=float)
    for d in rebalance_dates:
        g = df[df["date"] == d]
        if len(g) < 50:
            rets.append(np.nan); continue
        w = builder(g)
        if hedge:
            w, ratio = beta_hedge(w, g.set_index("ticker")["rolling_beta"])
            ratios.append(ratio)
        ret = g.set_index("ticker")["actual_forward_return"]
        gross = 0.5 * float((w * ret.reindex(w.index)).sum())      # 50% long / 50% short, as evaluate.py
        idx = w.index.union(prev.index)
        turnover = float((w.reindex(idx, fill_value=0) - prev.reindex(idx, fill_value=0)).abs().sum())
        cost = (turnover / 2) * COST_BPS / 10_000
        rets.append(gross - cost); turnovers.append(turnover / 2)
        prev = w[w != 0]
    return pd.Series(rets, index=rebalance_dates), (np.mean(ratios) if ratios else 1.0), np.mean(turnovers)


def summarize(period_rets, spy_period):
    r = period_rets.dropna()
    n = len(r)
    ann_ret = (1 + r).prod() ** (PERIODS_PER_YEAR / n) - 1
    ann_vol = r.std() * np.sqrt(PERIODS_PER_YEAR)
    cum = (1 + r).cumprod()
    out = {"periods": n, "ann_return": ann_ret, "ann_vol": ann_vol,
           "sharpe": ann_ret / ann_vol if ann_vol > 0 else np.nan,
           "max_drawdown": ((cum - cum.cummax()) / cum.cummax()).min()}
    both = pd.concat([r, spy_period], axis=1, keys=["y", "x"]).dropna()
    X = np.column_stack([np.ones(len(both)), both["x"].values])
    coef, *_ = np.linalg.lstsq(X, both["y"].values, rcond=None)
    resid = both["y"].values - X @ coef
    sigma2 = resid @ resid / (len(both) - 2)
    cov = sigma2 * np.linalg.inv(X.T @ X)
    out.update({"beta": coef[1], "alpha_ann": coef[0] * PERIODS_PER_YEAR,
                "alpha_t": coef[0] / np.sqrt(cov[0, 0]),
                "r2": 1 - (resid @ resid) / ((both["y"] - both["y"].mean()) ** 2).sum()})
    half = n // 2
    for name, part in (("sharpe_first_half", r.iloc[:half]), ("sharpe_second_half", r.iloc[half:])):
        a = (1 + part).prod() ** (PERIODS_PER_YEAR / len(part)) - 1
        v = part.std() * np.sqrt(PERIODS_PER_YEAR)
        out[name] = a / v if v > 0 else np.nan
    return out


def main():
    df, spy_fwd = load_inputs()
    rebalance_dates = np.sort(df["date"].unique())[::HORIZON]   # every 10th date, as evaluate.py
    spy_period = spy_fwd.reindex(rebalance_dates)

    rows, extra = {}, {}
    series = {}
    for name, (builder, hedge) in VARIANTS.items():
        s, ratio, turn = run_variant(df, rebalance_dates, builder, hedge)
        series[name] = s
        rows[name] = summarize(s, spy_period)
        extra[name] = (ratio, turn)

    # cross-check: our baseline must reproduce evaluate.py on the same rows
    ref = backtest_long_short(df[["date", "ticker", "predicted_score", "actual_forward_return"]])
    mine = rows["1 Baseline (live logic)"]
    # Not exact: evaluate.py counts names that change, we count weight changes, so the cost
    # differs slightly when the number of stocks varies by date. Within 1% = same logic.
    ok = abs(ref["sharpe_ratio"] - mine["sharpe"]) <= 0.01 * abs(ref["sharpe_ratio"])
    lines = [f"Cross-check vs evaluate.py: Sharpe {ref['sharpe_ratio']:.4f} vs {mine['sharpe']:.4f} -> "
             f"{'MATCH (within 1%; tiny cost-definition difference)' if ok else 'MISMATCH - do not trust the results below'}", ""]

    hdr = f"{'Variant':<26}{'AnnRet':>8}{'Vol':>8}{'Sharpe':>8}{'MaxDD':>8}{'Beta':>7}{'Alpha/yr':>10}{'AlphaT':>8}{'R2':>6}{'Sh 1st':>8}{'Sh 2nd':>8}{'Turn':>6}{'ShortScale':>11}"
    lines.append(hdr)
    for name, m in rows.items():
        ratio, turn = extra[name]
        lines.append(f"{name:<26}{m['ann_return']:>8.1%}{m['ann_vol']:>8.1%}{m['sharpe']:>8.2f}{m['max_drawdown']:>8.1%}"
                     f"{m['beta']:>7.2f}{m['alpha_ann']:>10.1%}{m['alpha_t']:>8.2f}{m['r2']:>6.2f}"
                     f"{m['sharpe_first_half']:>8.2f}{m['sharpe_second_half']:>8.2f}{turn:>6.2f}{ratio:>11.2f}")
    lines += ["", f"Periods: {rows['1 Baseline (live logic)']['periods']} non-overlapping 10-day periods; cost {COST_BPS} bps.",
              "Beta/Alpha: regression of each book's period return on SPY. Alpha t under about 2 = not significant.",
              "Turn = average fraction of the book traded per rebalance. ShortScale = average short-leg multiplier (1.00 = none).",
              "Beta-hedged books run a bigger short leg (more gross exposure), which lifts Sharpe by itself: compare Alpha t and Beta, not Sharpe alone.",
              "EXPLORATORY ONLY: reused period, today's sectors, flat costs. Treat a better number as an idea to test forward."]
    text = "\n".join(lines)
    print("\n" + text)
    REPORT_PATH.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {REPORT_PATH}")


if __name__ == "__main__":
    main()
