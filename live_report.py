"""
Live paper-trading report, built only from logs/rebalance_cycles.jsonl.
Read-only: it never touches Alpaca, the model or the logs. No network needed.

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


def frame(rec):
    return pd.DataFrame(rec["ranked_list"]).set_index("ticker")


rows = []
for a, b in zip(records[:-1], records[1:]):
    fa, fb = frame(a), frame(b)
    common = fa.index.intersection(fb.index)
    ret = (fb.loc[common, "close"] / fa.loc[common, "close"] - 1.0)
    w = fa.loc[common, "target_weight"]
    tradable = [t for t in common if t != "SPY"]
    long_ret = ret[[t for t in tradable if w[t] > 0]].mean()
    short_ret = ret[[t for t in tradable if w[t] < 0]].mean()
    ic = stats.spearmanr(fa.loc[tradable, "alpha_score"], ret[tradable])[0]
    spy = ret["SPY"] if "SPY" in ret.index else np.nan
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
print(f"SPY over the same periods: {(1 + df['spy']).prod() - 1:+.1%}")
print(f"Equal-weight universe: {(1 + df['universe_equal_weight']).prod() - 1:+.1%}")
peak = max(r["paper_account_equity"] for r in records)
print(f"Below peak (${peak:,.0f}): {end / peak - 1:+.1%}")
if n >= 3:
    ic_m, ic_se = df["rank_ic"].mean(), df["rank_ic"].std(ddof=1) / np.sqrt(n)
    ls_m, ls_se = df["long_minus_short"].mean(), df["long_minus_short"].std(ddof=1) / np.sqrt(n)
    print(f"Mean rank IC {ic_m:+.3f} (t = {ic_m / ic_se:+.2f}); mean long-minus-short {ls_m:+.2%} (t = {ls_m / ls_se:+.2f})")
    print("With so few periods these t-stats cannot separate skill from luck.")
