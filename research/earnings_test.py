"""
EXPLORATORY research: does "earnings improvement" help the ranking?

  earnings improvement = (latest quarter's profit - same quarter a year earlier)
                         / company market value

One new input, chosen before any result. The model is trained twice, without and
with it, on the same rows and settings. It does NOT touch the live system.

Pass rule, fixed before any result and stricter than last time because this past
period has now been tried several times. From 2018, ALL of:
  rank IC gain above zero with t >= 2.5 (non-overlapping periods),
  a higher long/short Sharpe at 10 bps, and a gain in at least 5 of the 7 years.

Needs data/features_dataset.parquet, data/edgar/ and data/raw_prices.parquet.
Run from the repo folder:   python research/earnings_test.py

LIMITS: figures count only from the SEC filing date, which is later than the first
earnings announcement, so part of any effect is missed. Survivorship bias applies.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import fundamentals_test as ft  # noqa: E402  (same data, training and measures)

ec = ft.ec
REPORT = Path(__file__).resolve().parent / "earnings_results.txt"
# Reported quarter-on-year-earlier profit changes in $ billions, to check the method on real data.
# The September and June rows are fourth quarters, which must be derived from annual reports.
KNOWN = [("AAPL", "2021-02-16", 6.52), ("AAPL", "2021-11-15", 7.88),
         ("MSFT", "2021-02-16", 3.81), ("MSFT", "2021-08-16", 5.26)]


def change_snapshots(facts):
    """After each filing: latest quarter's profit minus the same quarter a year before.

    The change in the 12-month total from one quarter to the next is exactly that
    difference, and it also covers fourth quarters, which are not reported alone.
    """
    part = facts[facts["concept"] == "net_income"].dropna(subset=["start"])
    rows = []
    for day in np.sort(part["filed"].dropna().unique()):
        day = pd.Timestamp(day)
        known = part[part["filed"] <= day]
        end = known["end"].max()
        earlier = known[known["end"] <= end - pd.Timedelta(days=60)]
        change = np.nan
        if not earlier.empty and 70 <= (end - earlier["end"].max()).days <= 120:
            now, before = ec.ttm_value(known, day), ec.ttm_value(earlier, day)
            if now is not None and before is not None:
                change = float(now - before)
        rows.append((day, change))
    return pd.DataFrame(rows, columns=["filed", "change"])


def on_days(days, snaps):
    """Latest change known on each date: from the day after filing, for up to 150 days."""
    left = days.sort_values("date").copy()
    left["date"] = left["date"].astype("datetime64[ns]")
    right = snaps.sort_values("filed").copy()
    right["filed"] = right["filed"].astype("datetime64[ns]")
    out = pd.merge_asof(left, right, left_on="date", right_on="filed", allow_exact_matches=False,
                        tolerance=pd.Timedelta(days=ft.EXPIRY_DAYS))
    return out.drop(columns=["filed"])


def passes(ic_gain, t_stat, sharpe_base, sharpe_new, years_up):
    return bool(ic_gain > 0 and t_stat >= 2.5 and sharpe_new > sharpe_base and years_up >= 5)


def build(dates_tickers, prices):
    out, have = [], dict(tuple(prices.groupby("ticker")))
    groups = list(dates_tickers.groupby("ticker"))
    for n, (t, days) in enumerate(groups, 1):
        path = ec.CACHE / f"{t}.csv"
        if t in have and path.exists():
            p = have[t]
            facts = pd.read_csv(path, parse_dates=["start", "end", "filed"])
            splits = p.loc[p["split"] > 0].set_index("date")["split"]
            priced = days.merge(p[["date", "raw_close"]], on="date", how="left")
            value = ft.ratios_for_ticker(priced, ft.snapshots(facts), splits)[["date", "market_cap"]]
            row = on_days(days, change_snapshots(facts)).merge(value, on="date", how="left")
            out.append(row)
        if n % 50 == 0:
            print(f"  earnings {n}/{len(groups)}", flush=True)
    out = pd.concat(out, ignore_index=True)
    out["earnings_change"] = out["change"] / out["market_cap"]
    return out


def size_check(data):
    lines, good = [], True
    for t, day, known in KNOWN:
        got = data[(data["ticker"] == t) & (data["date"] == pd.Timestamp(day))]["change"]
        value = got.iloc[0] / 1e9 if len(got) else np.nan
        ok = abs(value / known - 1) < 0.05
        good &= bool(ok)
        lines.append(f"  {t} seen on {day}: {value:+.2f}bn (reported {known:+.2f}bn) {'OK' if ok else 'CHECK'}")
    return good, lines


def main():
    df = pd.read_parquet(ft.ROOT / "data" / "features_dataset.parquet")
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df = ft.build_forward_return_labels(df, price_col="close", horizon_days=10)
    base_cols = [f"{c}_cs" for c in ft.FEATURE_COLUMNS]
    df = df.dropna(subset=["actual_forward_return", "label_rank"] + base_cols)
    df = df.sort_values(["date", "ticker"]).reset_index(drop=True)
    df = df.drop(columns=[c for c in ("earnings_change", "earnings_change_cs") if c in df.columns])

    print("Building earnings improvement (several minutes)...")
    data = build(df[["date", "ticker"]], ft.raw_prices(sorted(df["ticker"].unique())))
    good, lines = size_check(data)
    lines = ["Method check against reported figures:"] + lines
    if not good:
        print("\n".join(lines))
        raise SystemExit("Stopped: the quarterly figures look wrong, so the test cannot be trusted. Send this output.")

    df = df.merge(data[["date", "ticker", "earnings_change"]], on=["date", "ticker"], how="left")
    df["earnings_change_cs"] = df.groupby("date")["earnings_change"].rank(pct=True)
    recent = df[(df["date"] >= ft.TEST_FROM) & (df["ticker"] != "SPY")]
    lines.append(f"Rows with a value from 2018: {recent['earnings_change'].notna().mean():.0%}")

    results = {}
    for name, cols in (("without", base_cols), ("with", base_cols + ["earnings_change_cs"])):
        print(f"Training {name} (a few minutes)...")
        oos = ft.walk_forward(df, cols)
        oos = oos[oos["date"] >= ft.TEST_FROM]
        results[name] = (ft.compute_ic(oos), ft.backtest_long_short(oos))

    (ic0, bt0), (ic1, bt1) = results["without"], results["with"]
    gain = (ic1 - ic0).dropna()

    def t_of(x):
        return x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))

    apart = gain.iloc[::10]
    other = [t_of(gain.iloc[k::10]) for k in range(10)]
    by_year = gain.groupby(gain.index.year).mean()
    years_up = int((by_year > 0).sum())

    lines += ["", f"{'':<10}{'rank IC':>9}{'Sharpe':>8}{'return/yr':>11}{'max drawdown':>14}"]
    for name, (ic, bt) in results.items():
        lines.append(f"{name:<10}{ic.mean():>9.4f}{bt['sharpe_ratio']:>8.2f}"
                     f"{bt['annualized_return']:>11.1%}{bt['max_drawdown']:>14.1%}")
    lines += ["", "IC gain by year: " + ", ".join(f"{y} {v:+.3f}" for y, v in by_year.items())
              + f"  ({years_up} of {len(by_year)} up)",
              f"IC gain on {len(apart)} non-overlapping periods: {apart.mean():+.4f} (t = {t_of(apart):+.2f})",
              f"For information, t from the 10 possible starting days: {min(other):+.2f} to {max(other):+.2f}",
              "VERDICT (rule fixed beforehand): "
              + ("PASS - worth a paper forward test"
                 if passes(apart.mean(), t_of(apart), bt0["sharpe_ratio"], bt1["sharpe_ratio"], years_up)
                 else "FAIL - earnings improvement is not shown to help"),
              "EXPLORATORY ONLY: reused period, survivorship bias."]
    text = "\n".join(lines)
    print("\n" + text)
    REPORT.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {REPORT}")


if __name__ == "__main__":
    main()
