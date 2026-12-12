"""
Live paper-trading report, built from logs/rebalance_cycles.jsonl.
Read-only: it never touches Alpaca, the model or the logs.
The bot no longer logs SPY (it is left out of the ranking), so SPY prices missing
from the log are downloaded from Yahoo with yfinance. If that fails, the report
still runs and says that the SPY comparison is not available.

For each period between two rebalances it measures, using the closing prices
logged at each rebalance (price return only, dividends excluded):
  long 50, short 50, long minus short, the account, SPY, and the rank IC
  (how well the model's scores ordered the next period's returns).

Usage:  python live_report.py [path/to/rebalance_cycles.jsonl]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

path = Path(sys.argv[1] if len(sys.argv) > 1 else "logs/rebalance_cycles.jsonl")
records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
if len(records) < 2:
    raise SystemExit("Need at least 2 rebalance records to measure a period.")


def logged_spy(rec):
    return next((x["close"] for x in rec["ranked_list"] if x["ticker"] == "SPY"), None)


def price_time(rec):
    """(last day whose price the run could have seen, True if that price is a final close). UTC."""
    t = pd.Timestamp(rec["timestamp_utc"]).tz_convert("UTC")
    minutes = t.hour * 60 + t.minute
    day = t.tz_localize(None).normalize()
    if minutes < 13 * 60 + 30:  # before the US market opens: the previous close
        return day - pd.Timedelta(days=1), True
    return day, minutes >= 21 * 60  # during the session the logged price is not final


def spy_prices(recs):
    """One SPY price per record: the logged one, else Yahoo's close (NaN if unavailable)."""
    prices = [logged_spy(r) for r in recs]
    missing = [i for i, p in enumerate(prices) if p is None]
    if not missing:
        return prices
    close = pd.Series(dtype=float)
    try:
        import yfinance as yf
        data = yf.download(
            "SPY", start=(price_time(recs[0])[0] - pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
            end=(price_time(recs[-1])[0] + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            auto_adjust=False, progress=False,  # actual prices, dividends excluded like the stocks
        )
        close = data["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = close.dropna()
    except Exception as e:
        print(f"Could not get SPY prices with yfinance: {type(e).__name__}: {e}")

    def lookup(day):
        seen = close[close.index <= day] if len(close) else close
        if len(seen) and (day - seen.index[-1]).days <= 4:  # never use a stale price
            return float(seen.iloc[-1])
        return np.nan

    gaps = []  # check the download against the SPY prices that were logged
    for rec, logged in zip(recs, prices):
        day, final = price_time(rec)
        if logged is not None and final and not np.isnan(lookup(day)):
            gaps.append(abs(lookup(day) / logged - 1.0))
    if gaps:
        print(f"SPY check: download vs logged price on {len(gaps)} records, largest gap {max(gaps):.2%}")
        if max(gaps) > 0.002:
            print("WARNING: the downloaded SPY prices do not match the log. Do not trust the SPY figures.")

    for i in missing:
        day, final = price_time(recs[i])
        prices[i] = lookup(day)
        if not np.isnan(prices[i]):
            note = "" if final else " (approximate: the run was not after a final close)"
            print(f"SPY for the {recs[i]['date']} record: ${prices[i]:.2f} from Yahoo{note}")
    return prices


def frame(rec):
    return pd.DataFrame(rec["ranked_list"]).set_index("ticker")


spy_px = spy_prices(records)
rows = []
for i, (a, b) in enumerate(zip(records[:-1], records[1:])):
    fa, fb = frame(a), frame(b)
    common = fa.index.intersection(fb.index)
    ret = (fb.loc[common, "close"] / fa.loc[common, "close"] - 1.0)
    w = fa.loc[common, "target_weight"]
    tradable = [t for t in common if t != "SPY"]
    long_ret = ret[[t for t in tradable if w[t] > 0]].mean()
    short_ret = ret[[t for t in tradable if w[t] < 0]].mean()
    ic = stats.spearmanr(fa.loc[tradable, "alpha_score"], ret[tradable])[0]
    spy = spy_px[i + 1] / spy_px[i] - 1.0 if spy_px[i] is not None and spy_px[i + 1] is not None else np.nan
    acct = b["paper_account_equity"] / a["paper_account_equity"] - 1.0
    rows.append({
        "from": a["date"], "to": b["date"],
        "long50": long_ret, "short50": short_ret, "long_minus_short": long_ret - short_ret,
        "account": acct, "spy": spy, "rank_ic": ic,
        "universe_equal_weight": ret[tradable].mean(),
    })

df = pd.DataFrame(rows)
pct = lambda s: (s * 100).map("{:+.1f}%".format)
show = df.copy()
for c in ["long50", "short50", "long_minus_short", "account", "spy", "universe_equal_weight"]:
    show[c] = pct(show[c])
show["rank_ic"] = show["rank_ic"].map("{:+.2f}".format)
print(show.to_string(index=False))

n = len(df)
start, end = records[0]["paper_account_equity"], records[-1]["paper_account_equity"]
print(f"\nPeriods: {n}")
print(f"Account since start: {end / start - 1:+.1%} (from ${start:,.0f} to ${end:,.0f})")
gaps = int(df["spy"].isna().sum())
if gaps:  # a total that silently skips periods would not be comparable with the account
    print(f"SPY over the same periods: not available (no SPY price for {gaps} of {n} periods)")
else:
    print(f"SPY over the same periods: {(1 + df['spy']).prod() - 1:+.1%}")
print(f"Equal-weight universe: {(1 + df['universe_equal_weight']).prod() - 1:+.1%}")
peak = max(r["paper_account_equity"] for r in records)
print(f"Below peak (${peak:,.0f}): {end / peak - 1:+.1%}")
if n >= 3:
    ic_m, ic_se = df["rank_ic"].mean(), df["rank_ic"].std(ddof=1) / np.sqrt(n)
    ls_m, ls_se = df["long_minus_short"].mean(), df["long_minus_short"].std(ddof=1) / np.sqrt(n)
    print(f"Mean rank IC {ic_m:+.3f} (t = {ic_m / ic_se:+.2f}); mean long-minus-short {ls_m:+.2%} (t = {ls_m / ls_se:+.2f})")
    print("With so few periods these t-stats cannot separate skill from luck.")
