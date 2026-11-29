"""
Untouched-holdout evaluation of the FROZEN deployed model.

The model (models/best_model.pkl) was trained and evaluated on price data that
ends in December 2024, and live trading began in August 2026. This script scores
the frozen model on 2025-01-01 up to the start of live trading, a period that
was never used for training or debugging the deployed model. No retraining and
no tuning happens here.

RUN IT ONCE. It refuses to run again unless you pass --force, because adjusting
the model after looking at holdout results would make the holdout meaningless.

Usage (from the repo root, with the same environment used for training):
    python holdout_eval.py

It downloads about 3 years of daily prices for the tickers in data/universe.txt
(a few minutes) and writes holdout_report.txt.

Caveats: the universe is today's S&P 500 (survivorship bias), costs are a flat
10 bps, and about 40 non-overlapping 10-day periods give limited statistical power.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from cv_splitter import build_forward_return_labels
from features import (
    FEATURE_COLUMNS,
    compute_liquidity_filter,
    compute_momentum_features,
    compute_rolling_beta,
    compute_technical_features,
    compute_volatility_features,
    cross_sectional_rank,
)

UNIVERSE_PATH = Path("data") / "universe.txt"
MODEL_PATH = Path("models") / "best_model.pkl"
REPORT_PATH = Path("holdout_report.txt")

DOWNLOAD_START = "2023-10-02"   # enough history for the 252-day features
DOWNLOAD_END = "2026-08-07"     # exclusive; live trading started 2026-08-07
HOLDOUT_START = "2025-01-01"
HORIZON_DAYS = 10
REBALANCE_DAYS = 10
COST_BPS = 10.0
TOP_FRACTION = 0.10             # top and bottom decile, as in live trading

BATCH_SIZE, BATCH_PAUSE, MAX_RETRIES, MAX_MISSING_FRACTION = 50, 2, 2, 0.15


# ----------------------------------------------------------------- data
def download_prices(tickers, start, end):
    import yfinance as yf

    frames, failed = [], []
    batches = [tickers[i:i + BATCH_SIZE] for i in range(0, len(tickers), BATCH_SIZE)]
    for n, batch in enumerate(batches, 1):
        print(f"[+] price batch {n}/{len(batches)} ({len(batch)} tickers)...")
        data = None
        for _ in range(MAX_RETRIES + 1):
            try:
                data = yf.download(tickers=batch, start=start, end=end, auto_adjust=True,
                                   group_by="ticker", threads=True, progress=False)
                break
            except Exception as exc:  # noqa: BLE001
                print(f"    retrying after error: {exc}")
                time.sleep(BATCH_PAUSE)
        if data is None or data.empty:
            failed.extend(batch)
            continue
        for t in batch:
            try:
                df = data[t].copy() if len(batch) > 1 else data.copy()
                df = df.dropna(subset=["Close"])
                if df.empty:
                    failed.append(t)
                    continue
                df = df.reset_index().rename(columns={"Date": "date", "Close": "close", "Volume": "volume"})
                df["ticker"] = t
                frames.append(df[["date", "ticker", "close", "volume"]])
            except Exception:  # noqa: BLE001
                failed.append(t)
        time.sleep(BATCH_PAUSE)

    if len(failed) / max(len(tickers), 1) > MAX_MISSING_FRACTION:
        raise SystemExit(f"Too many tickers failed to download ({len(failed)}/{len(tickers)}).")
    if failed:
        print(f"[!] {len(failed)} tickers had no data and were dropped: {failed[:20]}")
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    if "SPY" not in set(out["ticker"]):
        raise SystemExit("SPY is missing from the downloaded data; it is needed for rolling beta.")
    return out


# ------------------------------------------------------------- features
def make_frame(price_df):
    """Same feature code as training and live trading."""
    df = compute_momentum_features(price_df)
    df = compute_volatility_features(df)
    df = compute_rolling_beta(df, benchmark_ticker="SPY")
    df = compute_technical_features(df)
    df = compute_liquidity_filter(df)   # computed, but (as in live trading) not used to drop stocks
    df = cross_sectional_rank(df, FEATURE_COLUMNS)  # ranks include SPY, as in training
    return build_forward_return_labels(df, price_col="close", horizon_days=HORIZON_DAYS)


def score_frame(df, model):
    cs_cols = [f"{c}_cs" for c in FEATURE_COLUMNS]
    df = df[df["date"] >= pd.Timestamp(HOLDOUT_START)]
    spy_fwd = df[df["ticker"] == "SPY"].set_index("date")["actual_forward_return"].dropna()
    ok = df.dropna(subset=cs_cols + ["actual_forward_return"])
    ok = ok[ok["ticker"] != "SPY"].copy()          # SPY is a benchmark, not traded
    ok["predicted_score"] = model.predict(ok[cs_cols])
    cols = ["date", "ticker", "predicted_score", "actual_forward_return"]
    return ok[cols].reset_index(drop=True), spy_fwd


# -------------------------------------------------------------- metrics
def t_stat(x):
    x = pd.Series(x).dropna()
    if len(x) < 3 or x.std() == 0:
        return float("nan")
    return float(x.mean() / (x.std() / math.sqrt(len(x))))


def ols_alpha_beta(y, x):
    """OLS of y on x with an intercept. Returns beta, per-period alpha, their t-stats, R^2."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    sigma2 = resid @ resid / (n - 2)
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
    sst = ((y - y.mean()) ** 2).sum()
    return {"alpha": coef[0], "beta": coef[1], "t_alpha": coef[0] / se[0], "t_beta": coef[1] / se[1],
            "r2": 1 - (resid @ resid) / sst if sst > 0 else float("nan"), "n": n}


def analyze(ev, spy_fwd):
    ppy = 252 / REBALANCE_DAYS
    dates = np.sort(ev["date"].unique())
    reb = dates[::REBALANCE_DAYS]               # non-overlapping 10-day periods

    ics = {}
    for d, g in ev.groupby("date"):
        if g["predicted_score"].nunique() > 1 and g["actual_forward_return"].nunique() > 1:
            ics[d] = spearmanr(g["predicted_score"], g["actual_forward_return"])[0]
    ic = pd.Series(ics).sort_index()
    ic_np = ic.reindex(pd.DatetimeIndex(reb)).dropna()

    tmp = ev.copy()
    tmp["decile"] = tmp.groupby("date")["predicted_score"].transform(
        lambda s: pd.qcut(s, 10, labels=False, duplicates="drop") + 1)
    deciles = tmp.groupby("decile")["actual_forward_return"].mean()

    rows, prev_l, prev_s = [], set(), set()
    for d in reb:
        g = ev[ev["date"] == d].sort_values("predicted_score", ascending=False)
        k = max(1, math.ceil(len(g) * TOP_FRACTION))
        top, bottom = g.head(k), g.tail(k)
        lset, sset = set(top["ticker"]), set(bottom["ticker"])
        turnover = len(lset ^ prev_l) + len(sset ^ prev_s)
        cost = turnover / max(len(lset) + len(sset), 1) * COST_BPS / 1e4
        lret, sret = top["actual_forward_return"].mean(), bottom["actual_forward_return"].mean()
        rows.append({"date": pd.Timestamp(d), "long": lret, "short": sret,
                     "uni": g["actual_forward_return"].mean(),
                     "spy": spy_fwd.get(pd.Timestamp(d), np.nan),
                     "ls": lret - sret, "net50": (lret - sret) / 2 - cost})
        prev_l, prev_s = lset, sset
    per = pd.DataFrame(rows).set_index("date")

    net = per["net50"]
    cum = (1 + net).cumprod()
    ann_ret = cum.iloc[-1] ** (ppy / len(net)) - 1
    ann_vol = net.std() * math.sqrt(ppy)
    reg_df = per.dropna(subset=["spy"])
    reg = ols_alpha_beta(reg_df["net50"], reg_df["spy"]) if len(reg_df) > 5 else None

    return {
        "n_dates": len(dates), "n_periods": len(per), "first": pd.Timestamp(dates[0]), "last": pd.Timestamp(dates[-1]),
        "tickers": int(ev.groupby("date")["ticker"].count().median()),
        "ic_mean": ic.mean(), "ic_std": ic.std(), "ic_ir": ic.mean() / ic.std(),
        "ic_np_mean": ic_np.mean(), "ic_np_t": t_stat(ic_np), "ic_pos_frac": float((ic_np > 0).mean()),
        "deciles": deciles, "per": per,
        "ls_mean": per["ls"].mean(), "ls_t": t_stat(per["ls"]), "ls_pos_frac": float((per["ls"] > 0).mean()),
        "long_excess": (per["long"] - per["uni"]).mean(), "long_excess_t": t_stat(per["long"] - per["uni"]),
        "short_excess": (per["short"] - per["uni"]).mean(),
        "ann_ret": ann_ret, "ann_vol": ann_vol, "sharpe": ann_ret / ann_vol if ann_vol > 0 else float("nan"),
        "max_dd": float(((cum - cum.cummax()) / cum.cummax()).min()),
        "reg": reg, "ppy": ppy,
        "quarterly": ic.groupby(ic.index.to_period("Q")).agg(["mean", "count"]),
    }


def format_report(r):
    p = lambda x: f"{x * 100:+.2f}%"  # noqa: E731
    L = []
    L.append("UNTOUCHED HOLDOUT: frozen model (models/best_model.pkl), no retraining, run once")
    L.append(f"Scored dates: {r['first'].date()} to {r['last'].date()} ({r['n_dates']} dates, "
             f"about {r['tickers']} stocks per date, {r['n_periods']} non-overlapping 10-day periods)")
    L.append("Universe: today's S&P 500 list (survivorship bias); SPY excluded from trading; 10 bps cost.\n")
    L.append("INFORMATION COEFFICIENT (daily Spearman rank correlation, prediction vs next 10-day return)")
    L.append(f"  mean IC (all dates)        : {r['ic_mean']:+.4f}   std {r['ic_std']:.4f}   IC-IR {r['ic_ir']:.3f}")
    L.append(f"  non-overlapping periods    : mean {r['ic_np_mean']:+.4f}   t-stat {r['ic_np_t']:.2f}   "
             f"positive in {r['ic_pos_frac']:.0%} of periods")
    L.append("  (backtest mean IC was about +0.016; a t-stat above ~2 is conventionally significant)\n")
    L.append("AVERAGE 10-DAY RETURN BY PREDICTED DECILE (1 = lowest score, 10 = highest)")
    L.append("  " + "  ".join(f"D{int(i)} {v * 100:+.2f}%" for i, v in r["deciles"].items()) + "\n")
    L.append(f"LONG-SHORT (top 10% minus bottom 10%, equal weight), {r['n_periods']} periods")
    L.append(f"  mean spread per period     : {p(r['ls_mean'])}   t-stat {r['ls_t']:.2f}   "
             f"positive in {r['ls_pos_frac']:.0%} of periods")
    L.append(f"  long leg vs universe       : {p(r['long_excess'])} per period (t {r['long_excess_t']:.2f})")
    L.append(f"  short leg vs universe      : {p(r['short_excess'])} per period (negative is good for the short leg)\n")
    L.append("COST-ADJUSTED BACKTEST (50% long / 50% short, as in the original evaluation)")
    L.append(f"  annualized return {r['ann_ret']:+.1%}   volatility {r['ann_vol']:.1%}   "
             f"Sharpe {r['sharpe']:.2f}   max drawdown {r['max_dd']:.1%}\n")
    if r["reg"]:
        g = r["reg"]
        L.append("MARKET EXPOSURE (regression of the cost-adjusted strategy on SPY, same 10-day periods)")
        L.append(f"  beta {g['beta']:+.2f} (t {g['t_beta']:.2f})   alpha {g['alpha'] * r['ppy']:+.1%} per year "
                 f"(t {g['t_alpha']:.2f})   R-squared {g['r2']:.2f}   n={g['n']}\n")
    L.append("MEAN IC BY QUARTER (all dates, descriptive)")
    for q, row in r["quarterly"].iterrows():
        L.append(f"  {q}: {row['mean']:+.3f}  ({int(row['count'])} dates)")
    L.append("\nRead this once. Do not adjust the model, features or settings in response to it.")
    return "\n".join(L)


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="run again even though a report already exists")
    args = ap.parse_args()
    if REPORT_PATH.exists() and not args.force:
        print(f"{REPORT_PATH} already exists. The holdout is meant to be run once; use --force to override.")
        return 1

    import joblib

    tickers = [t.strip() for t in UNIVERSE_PATH.read_text().splitlines() if t.strip()]
    price_df = download_prices(tickers, DOWNLOAD_START, DOWNLOAD_END)
    model = joblib.load(MODEL_PATH)
    ev, spy_fwd = score_frame(make_frame(price_df), model)
    report = format_report(analyze(ev, spy_fwd))
    print("\n" + report)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"\nSaved to {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
