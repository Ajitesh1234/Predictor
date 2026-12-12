"""
EXPLORATORY research: do four company-financial ratios from SEC filings improve the
ranking? It trains the model twice, without and with them, on the same rows and with
the same purged walk-forward as train_model.py, then compares the two.

It does NOT touch the live system, the saved model or the saved predictions.

Ratios (chosen before any result): earnings yield, cash-flow yield, book-to-price,
return on equity. Revenue is left out because its data coverage failed.
Pass rule (fixed before any result), measured from 2018 onwards:
  the gain in rank IC is positive with t >= 2 (non-overlapping periods), AND
  the long/short Sharpe at 10 bps is higher than without the ratios.

Needs data/features_dataset.parquet and data/edgar/ (from edgar_coverage.py).
Run from the repo folder:   python research/fundamentals_test.py

HONEST LIMITS: past period already inspected, survivorship bias, companies with
several share classes can get a wrong market value. A pass only justifies a forward
test on paper; it is never a reason to change the live system directly.
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import edgar_coverage as ec  # noqa: E402
from cv_splitter import PurgedWalkForwardSplit, build_forward_return_labels  # noqa: E402
from evaluate import backtest_long_short, compute_ic  # noqa: E402
from features import FEATURE_COLUMNS  # noqa: E402

PRICES = ROOT / "data" / "raw_prices.parquet"
REPORT = Path(__file__).resolve().parent / "fundamentals_results.txt"
RATIOS = ["earnings_yield", "cashflow_yield", "book_to_price", "roe"]
EXPIRY_DAYS = 150  # a filing is replaced every quarter; after this long it is stale
TEST_FROM = pd.Timestamp("2018-01-01")
# Roughly known company values in $ billions, to catch a units or stock-split mistake
KNOWN = [("AAPL", "2020-12-31", 2250), ("MSFT", "2020-12-31", 1680), ("NVDA", "2020-12-31", 323),
         ("MSFT", "2023-12-29", 2795), ("NVDA", "2023-12-29", 1223)]


def snapshots(facts):
    """What was known after each filing: profit, cash flow, equity and share count."""
    parts = {c: facts[facts["concept"] == c] for c in ("net_income", "op_cash_flow", "equity", "shares")}
    rows = []
    for day in np.sort(facts["filed"].dropna().unique()):
        day = pd.Timestamp(day)
        shares, ref = np.nan, pd.NaT
        seen = ec.known_on(parts["shares"], day)
        if not seen.empty:
            r = seen.loc[seen["end"].idxmax()]
            if (day - r["end"]).days <= ec.MAX_AGE_DAYS:
                # cover-page counts are as of `end`; statement counts are restated as of `filed`
                shares, ref = r["val"], r["end"] if r["priority"] == 0 else r["filed"]
        rows.append((day, ec.ttm_value(parts["net_income"], day), ec.ttm_value(parts["op_cash_flow"], day),
                     ec.instant_value(parts["equity"], day), shares, ref))
    out = pd.DataFrame(rows, columns=["filed", "income", "cash_flow", "equity", "shares", "shares_ref"])
    for c in ("income", "cash_flow", "equity", "shares"):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    out["shares_ref"] = pd.to_datetime(out["shares_ref"])
    return out


def ratios_for_ticker(days, snaps, splits):
    """Add the four ratios to one stock's daily rows. Filings count from the next day."""
    left = days.sort_values("date").copy()
    left["date"] = left["date"].astype("datetime64[ns]")
    right = snaps.sort_values("filed").copy()
    right["filed"] = right["filed"].astype("datetime64[ns]")
    m = pd.merge_asof(left, right, left_on="date", right_on="filed", allow_exact_matches=False,
                      tolerance=pd.Timedelta(days=EXPIRY_DAYS))
    # raw_close is split-adjusted by Yahoo, so scale the old share count by the later splits
    factor = np.array([np.prod(splits[splits.index > r].values) if pd.notna(r) else np.nan
                       for r in m["shares_ref"]])
    cap = m["raw_close"] * m["shares"] * factor
    cap = cap.where(cap > 0)
    m["market_cap"] = cap
    m["earnings_yield"] = m["income"] / cap
    m["cashflow_yield"] = m["cash_flow"] / cap
    m["book_to_price"] = m["equity"] / cap
    m["roe"] = m["income"] / m["equity"].where(m["equity"] > 0)
    return m[["date", "ticker", "market_cap"] + RATIOS]


def add_ratios(df, ratios):
    """Attach the SEC ratios and their ranks, replacing any older columns of the same name."""
    old = [c for r in RATIOS for c in (r, f"{r}_cs") if c in df.columns]
    out = df.drop(columns=old).merge(ratios[["date", "ticker"] + RATIOS], on=["date", "ticker"], how="left")
    for r in RATIOS:
        out[f"{r}_cs"] = out.groupby("date")[r].rank(pct=True)
    return out


def walk_forward(df, columns):
    """Out-of-sample predictions, same settings as train_model.py."""
    splitter = PurgedWalkForwardSplit(n_splits=5, label_horizon_days=10, embargo_days=10)
    out = []
    for train_idx, test_idx in splitter.split(df["date"]):
        train, test = df.iloc[train_idx], df.iloc[test_idx].copy()
        model = lgb.LGBMRanker(objective="lambdarank", n_estimators=200, learning_rate=0.05,
                               num_leaves=31, min_child_samples=50, random_state=42, verbose=-1)
        model.fit(train[columns], pd.qcut(train["label_rank"], 5, labels=False, duplicates="drop"),
                  group=train.groupby("date").size().values)
        test["predicted_score"] = model.predict(test[columns])
        out.append(test[["date", "ticker", "predicted_score", "actual_forward_return"]])
    return pd.concat(out, ignore_index=True)


def passes(ic_gain, t_stat, sharpe_base, sharpe_new):
    return bool(ic_gain > 0 and t_stat >= 2 and sharpe_new > sharpe_base)


def raw_prices(tickers):
    """Daily price adjusted for splits but not dividends, plus split dates (cached)."""
    if PRICES.exists():
        return pd.read_parquet(PRICES)
    import yfinance as yf
    frames = []
    for i in range(0, len(tickers), 50):
        data = yf.download(tickers[i:i + 50], start="2015-01-01", auto_adjust=False, actions=True,
                           group_by="ticker", progress=False)
        for t in tickers[i:i + 50]:
            if t in data.columns.get_level_values(0):
                one = data[t].reindex(columns=["Close", "Stock Splits"]).dropna(subset=["Close"])
                frames.append(pd.DataFrame({"date": one.index.tz_localize(None), "ticker": t,
                                            "raw_close": one["Close"].values,
                                            "split": one["Stock Splits"].fillna(0).values}))
        print(f"  prices {min(i + 50, len(tickers))}/{len(tickers)}", flush=True)
    if len(frames) < 0.9 * len(tickers):  # do not cache a half-failed download
        raise SystemExit(f"Yahoo returned prices for only {len(frames)} of {len(tickers)} stocks. Try again later.")
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(PRICES, index=False)
    return out


def build_ratios(dates_tickers, prices):
    out, have = [], dict(tuple(prices.groupby("ticker")))
    groups = list(dates_tickers.groupby("ticker"))
    for n, (t, days) in enumerate(groups, 1):
        path = ec.CACHE / f"{t}.csv"
        if t in have and path.exists():
            p = have[t]
            splits = p.loc[p["split"] > 0].set_index("date")["split"]
            days = days.merge(p[["date", "raw_close"]], on="date", how="left")
            facts = pd.read_csv(path, parse_dates=["start", "end", "filed"])
            out.append(ratios_for_ticker(days, snapshots(facts), splits))
        if n % 50 == 0:
            print(f"  ratios {n}/{len(groups)}", flush=True)
    return pd.concat(out, ignore_index=True)


def size_check(ratios):
    lines, good = [], True
    for t, day, known in KNOWN:
        got = ratios[(ratios["ticker"] == t) & (ratios["date"] == pd.Timestamp(day))]["market_cap"]
        value = got.iloc[0] / 1e9 if len(got) else np.nan
        ok = abs(value / known - 1) < 0.15
        good &= bool(ok)
        lines.append(f"  {t} {day}: ${value:,.0f}bn (roughly ${known:,}bn) {'OK' if ok else 'CHECK'}")
    return good, lines


def main():
    df = pd.read_parquet(ROOT / "data" / "features_dataset.parquet")
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df = build_forward_return_labels(df, price_col="close", horizon_days=10)
    base_cols = [f"{c}_cs" for c in FEATURE_COLUMNS]
    df = df.dropna(subset=["actual_forward_return", "label_rank"] + base_cols)
    df = df.sort_values(["date", "ticker"]).reset_index(drop=True)

    print("Getting prices for company values (only the first time)...")
    prices = raw_prices(sorted(df["ticker"].unique()))
    print("Building ratios (several minutes)...")
    ratios = build_ratios(df[["date", "ticker"]], prices)

    good, lines = size_check(ratios)
    lines = ["Company value check:"] + lines
    if not good:
        print("\n".join(lines))
        raise SystemExit("Stopped: company values look wrong, so the ratios cannot be trusted. Send this output.")

    df = add_ratios(df, ratios)
    new_cols = [f"{r}_cs" for r in RATIOS]
    recent = df[(df["date"] >= TEST_FROM) & (df["ticker"] != "SPY")]
    lines.append("Rows with a value from 2018: " + ", ".join(f"{r} {recent[r].notna().mean():.0%}" for r in RATIOS))

    results = {}
    for name, cols in (("without ratios", base_cols), ("with ratios", base_cols + new_cols)):
        print(f"Training {name} (a few minutes)...")
        oos = walk_forward(df, cols)
        oos = oos[oos["date"] >= TEST_FROM]
        results[name] = (compute_ic(oos), backtest_long_short(oos))

    (ic0, bt0), (ic1, bt1) = results["without ratios"], results["with ratios"]
    gain = (ic1 - ic0).dropna()
    apart = gain.iloc[::10]  # non-overlapping 10-day periods
    t_stat = apart.mean() / (apart.std(ddof=1) / np.sqrt(len(apart)))

    lines += ["", f"{'':<16}{'rank IC':>9}{'Sharpe':>8}{'return/yr':>11}{'max drawdown':>14}"]
    for name, (ic, bt) in results.items():
        lines.append(f"{name:<16}{ic.mean():>9.4f}{bt['sharpe_ratio']:>8.2f}"
                     f"{bt['annualized_return']:>11.1%}{bt['max_drawdown']:>14.1%}")
    by_year = gain.groupby(gain.index.year).mean()
    lines += ["", "IC gain by year: " + ", ".join(f"{y} {v:+.3f}" for y, v in by_year.items()),
              f"IC gain on {len(apart)} non-overlapping periods: {apart.mean():+.4f} (t = {t_stat:+.2f})",
              "VERDICT (rule fixed beforehand): "
              + ("PASS - worth a paper forward test" if passes(apart.mean(), t_stat, bt0["sharpe_ratio"], bt1["sharpe_ratio"])
                 else "FAIL - the ratios are not shown to help"),
              "EXPLORATORY ONLY: reused period, survivorship bias."]
    text = "\n".join(lines)
    print("\n" + text)
    REPORT.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {REPORT}")


if __name__ == "__main__":
    main()
