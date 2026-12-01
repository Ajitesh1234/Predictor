"""
EXPLORATORY research: does the LightGBM model beat dead-simple rules?

Every strategy below uses the SAME out-of-sample rows, the SAME timing (every 10th
date), the SAME portfolio (top decile long / bottom decile short, 50/50) and the SAME
10 bps cost as the live logic. Only the score that ranks the stocks changes:

  * the LightGBM model's saved scores
  * eight single-feature rules (direction fixed IN ADVANCE from textbook finance,
    not picked after seeing results)
  * one equal-weight blend of three textbook factors
  * random scores, repeated 20 times (shows how much Sharpe pure luck can give)

ma_50_200_cross is left out: it only has two values, so deciles are meaningless.

Needs data/oos_predictions.parquet and data/features_dataset.parquet. Run from the
repo folder:   python research/simple_baselines.py

HONEST LIMITS: reused period, flat costs, survivorship bias. If a simple rule matches
the model, the model adds little. If the model wins, it is still only an idea to test
forward.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neutral_research as nr  # noqa: E402  (re-uses the same portfolio and statistics code)

REPORT_PATH = Path(__file__).resolve().parent / "simple_baselines_results.txt"
N_RANDOM = 20

# name: (feature, +1 = buy high values / -1 = buy low values). Fixed before any run.
SINGLE_FEATURES = {
    "Momentum 12-1 (buy winners)": ("mom_12_1", +1),
    "Momentum 6-1 (buy winners)": ("mom_6_1", +1),
    "Reversal (buy last month's losers)": ("mom_1m_reversal", -1),
    "Low volatility 60d": ("vol_60d", -1),
    "Low volatility 120d": ("vol_120d", -1),
    "Low beta": ("rolling_beta", -1),
    "Near 52-week high": ("dist_52w_high", +1),
    "RSI 14 (buy high RSI)": ("rsi_14", +1),
}


def load():
    for p in (nr.OOS_PATH, nr.FEATURES_PATH):
        if not p.exists():
            raise SystemExit(f"Missing {p}.")
    oos = pd.read_parquet(nr.OOS_PATH)
    oos["date"] = pd.to_datetime(oos["date"])
    cs_cols = sorted({f"{f}_cs" for f, _ in SINGLE_FEATURES.values()} | {"mom_12_1_cs", "dist_52w_high_cs", "vol_60d_cs"})
    feats = pd.read_parquet(nr.FEATURES_PATH, columns=["date", "ticker", "close"] + cs_cols)
    feats["date"] = pd.to_datetime(feats["date"])

    spy = feats[feats["ticker"] == "SPY"].sort_values("date").set_index("date")["close"]
    if spy.empty:
        raise SystemExit("SPY not found in features_dataset.parquet.")
    spy_fwd = spy.shift(-nr.HORIZON) / spy - 1

    df = oos.merge(feats.drop(columns=["close"]), on=["date", "ticker"], how="left")
    df = df[df["ticker"] != "SPY"]
    n0 = len(df)
    df = df.dropna(subset=cs_cols).reset_index(drop=True)
    print(f"[+] {len(df):,} rows kept of {n0:,}; {df['ticker'].nunique()} stocks, {df['date'].nunique():,} dates")
    return df, spy_fwd


def build_scores(df):
    scores = {"LightGBM model (live)": df["predicted_score"]}
    for name, (feat, sign) in SINGLE_FEATURES.items():
        scores[name] = sign * df[f"{feat}_cs"]
    scores["Blend: momentum + near-high + low-vol"] = (
        df["mom_12_1_cs"] + df["dist_52w_high_cs"] + (1 - df["vol_60d_cs"])) / 3
    return scores


def rank_ic(dfr, score):
    tmp = pd.DataFrame({"date": dfr["date"].values, "s": score, "r": dfr["actual_forward_return"].values})
    ics = [spearmanr(g["s"], g["r"])[0] for _, g in tmp.groupby("date")]
    ics = np.array(ics)
    return ics.mean(), ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics)))


def evaluate_score(dfr, score, dates, spy_period, rng):
    d = dfr[["date", "ticker", "actual_forward_return"]].copy()
    d["predicted_score"] = np.asarray(score) + rng.normal(0, 1e-9, len(d))   # break exact ties
    series, _, turn = nr.run_variant(d, dates, nr.w_baseline, False)
    m = nr.summarize(series, spy_period)
    m["ic"], m["ic_t"] = rank_ic(dfr, d["predicted_score"].values)
    m["turn"] = turn
    return m


def main():
    df, spy_fwd = load()
    dates = np.sort(df["date"].unique())[::nr.HORIZON]
    spy_period = spy_fwd.reindex(dates)
    rng = np.random.default_rng(42)

    # cross-check the model row against evaluate.py on the full (not subsampled) rows
    ref = nr.backtest_long_short(df[["date", "ticker", "predicted_score", "actual_forward_return"]])

    dfr = df[df["date"].isin(dates)].reset_index(drop=True)      # only rebalance dates matter
    scores_all = build_scores(df)
    scores = {k: v[df["date"].isin(dates).values].values for k, v in scores_all.items()}
    rows = {name: evaluate_score(dfr, sc, dates, spy_period, rng) for name, sc in scores.items()}

    rand = [evaluate_score(dfr, rng.random(len(dfr)), dates, spy_period, rng) for _ in range(N_RANDOM)]

    mine = rows["LightGBM model (live)"]["sharpe"]
    ok = abs(ref["sharpe_ratio"] - mine) <= 0.01 * abs(ref["sharpe_ratio"])
    lines = [f"Cross-check vs evaluate.py (model row): Sharpe {ref['sharpe_ratio']:.4f} vs {mine:.4f} -> "
             f"{'MATCH (within 1%)' if ok else 'MISMATCH - do not trust the results below'}", ""]
    lines.append(f"{'Strategy':<40}{'IC':>7}{'IC t':>6}{'AnnRet':>8}{'Sharpe':>8}{'MaxDD':>8}{'Beta':>6}{'Alpha/yr':>9}{'AlphaT':>7}{'Sh 1st':>7}{'Sh 2nd':>7}")
    for name, m in rows.items():
        lines.append(f"{name:<40}{m['ic']:>7.3f}{m['ic_t']:>6.1f}{m['ann_return']:>8.1%}{m['sharpe']:>8.2f}{m['max_drawdown']:>8.1%}"
                     f"{m['beta']:>6.2f}{m['alpha_ann']:>9.1%}{m['alpha_t']:>7.2f}{m['sharpe_first_half']:>7.2f}{m['sharpe_second_half']:>7.2f}")
    sh = np.array([r["sharpe"] for r in rand]); at = np.array([r["alpha_t"] for r in rand]); ic = np.array([r["ic"] for r in rand])
    lines.append(f"{'Random scores (' + str(N_RANDOM) + ' trials): range':<40}{'':>7}{'':>6}{'':>8}"
                 f"{sh.min():>5.2f}..{sh.max():<4.2f}{'':>8}{'':>6}{'':>9}{at.min():>4.1f}..{at.max():<4.1f}")
    n_periods = rows["LightGBM model (live)"]["periods"]
    lines += ["", f"Periods: {n_periods} non-overlapping 10-day periods; cost {nr.COST_BPS} bps; top/bottom decile, 50/50.",
              f"Random-score IC range: {ic.min():+.3f}..{ic.max():+.3f}. A real rule should clearly beat this luck band.",
              "Random scores trade almost the whole book every period, so they pay maximum cost and sit below zero: compare IC with the luck band, not Sharpe.",
              "IC t = t-stat of the mean rank IC over the non-overlapping periods. Alpha t under about 2 = not significant.",
              "Directions were fixed in advance (textbook), not chosen after seeing results.",
              "EXPLORATORY ONLY: reused period, flat costs, survivorship bias. A better number is an idea to test forward."]
    text = "\n".join(lines)
    print("\n" + text)
    REPORT_PATH.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {REPORT_PATH}")


if __name__ == "__main__":
    main()
