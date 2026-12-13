"""
Shadow forward test: how would two other versions of the strategy have done on
NEW data? Rules are fixed in FORWARD_TEST.md, written before the results.

It reads the bot's own log (stock scores and prices at each rebalance). It places
no orders, never contacts Alpaca and changes nothing in the live system.

Run from the repo folder:   python research/shadow_forward.py
(downloads the latest log from GitHub; or give a log file path as an argument)
The risk-sized version also downloads daily prices from Yahoo.
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

LOG_URL = "https://raw.githubusercontent.com/Ajitesh1234/Predictor/main/logs/rebalance_cycles.jsonl"
START = "2026-12-11"
COST_BPS = 10
NEEDED = 24  # completed 10-day periods before any verdict (about one year)
T_NEEDED = 2.5
SIZED_START = "2026-12-25"  # the risk-sized version was added later, so it starts later
VOL_DAYS = 60


def from_start(records):
    return [r for r in records if r["date"] >= START]


def frame(rec):
    return pd.DataFrame(rec["ranked_list"]).set_index("ticker").drop("SPY", errors="ignore")


def books(rec):
    """Capital weights picked at this rebalance."""
    w = frame(rec)["target_weight"]
    longs, shorts = w[w > 0].index, w[w < 0].index
    long_only = pd.Series(1 / len(longs), index=longs)
    long_short = pd.concat([0.5 * long_only, pd.Series(-0.5 / len(shorts), index=shorts)])
    return {"long_short": long_short, "long_only": long_only}


def moves(a, b):
    fa, fb = frame(a), frame(b)
    common = fa.index.intersection(fb.index)
    return fb.loc[common, "close"] / fa.loc[common, "close"] - 1


def book_return(weights, ret):
    """Gross return; a stock with no later price is left out and the rest scaled up."""
    total = 0.0
    for side in (weights[weights > 0], weights[weights < 0]):
        have = side[side.index.isin(ret.index)]
        if len(have):
            total += (have * ret.reindex(have.index)).sum() * side.sum() / have.sum()
    return total


def cost(new, old, bps):
    names = new.index.union(old.index)
    return (new.reindex(names, fill_value=0) - old.reindex(names, fill_value=0)).abs().sum() * bps / 10_000


def ten_day(records, cost_bps=COST_BPS):
    recs, rows = from_start(records), {}
    held = {"long_short": pd.Series(dtype=float), "long_only": pd.Series(dtype=float)}
    for a, b in zip(recs[:-1], recs[1:]):
        ret, row = moves(a, b), {}
        for name, w in books(a).items():
            row[name] = book_return(w, ret) - cost(w, held[name], cost_bps)
            held[name] = w
        row["all_stocks"] = ret.mean()
        row["rank_ic"] = frame(a)["alpha_score"].reindex(ret.index).rank().corr(ret.rank())
        rows[a["date"]] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def twenty_day(records, cost_bps=COST_BPS):
    """Long/short over completed pairs of periods: rebalanced once vs twice."""
    recs, rows = from_start(records), {}
    short_run = ten_day(records, cost_bps)
    held = pd.Series(dtype=float)
    for i in range(0, len(recs) - 2, 2):
        w = books(recs[i])["long_short"]
        hold20 = book_return(w, moves(recs[i], recs[i + 2])) - cost(w, held, cost_bps)
        held = w
        pair = short_run["long_short"].iloc[i:i + 2]
        rows[recs[i]["date"]] = {"hold10": (1 + pair).prod() - 1, "hold20": hold20}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["hold10", "hold20"])


def price_day(rec):
    """Last day whose closing price the run could have seen (US market opens 13:30 UTC)."""
    t = pd.Timestamp(rec["timestamp_utc"]).tz_convert("UTC")
    day = t.tz_localize(None).normalize()
    return day - pd.Timedelta(days=1) if t.hour * 60 + t.minute < 13 * 60 + 30 else day


def volatility(prices, rec):
    """Typical daily move of each stock over the last 60 trading days known then."""
    past = prices[prices.index <= price_day(rec)].tail(VOL_DAYS + 1)
    moves_ = past.pct_change(fill_method=None).iloc[1:]
    return moves_.std()[moves_.count() >= 40]


def sized_weights(weights, vol):
    """Same stocks and same money per side, but less in the jumpier ones."""
    vol = vol.reindex(weights.index)
    vol = vol.where(vol > 0).fillna(vol[vol > 0].median()).fillna(1.0)
    out = weights.copy()
    for side in (weights > 0, weights < 0):
        inverse = 1 / vol[side]
        out[side] = weights[side].sum() * inverse / inverse.sum()
    return out


def sized(records, vol_of, cost_bps=COST_BPS):
    """Risk-sized long/short next to the plain one, from its own start date."""
    recs, rows = [r for r in records if r["date"] >= SIZED_START], {}
    held = {"sized": pd.Series(dtype=float), "plain": pd.Series(dtype=float)}
    for a, b in zip(recs[:-1], recs[1:]):
        ret, row = moves(a, b), {}
        plain = books(a)["long_short"]
        for name, w in (("sized", sized_weights(plain, vol_of(a))), ("plain", plain)):
            row[name] = book_return(w, ret) - cost(w, held[name], cost_bps)
            held[name] = w
        rows[a["date"]] = row
    return pd.DataFrame.from_dict(rows, orient="index", columns=["sized", "plain"])


def download_prices(records):
    """Daily closes for every stock picked since the sized version started."""
    import yfinance as yf
    recs = [r for r in records if r["date"] >= SIZED_START]
    names = sorted({t for r in recs for w in books(r).values() for t in w.index})
    close = yf.download(names, start=(price_day(recs[0]) - pd.Timedelta(days=130)).strftime("%Y-%m-%d"),
                        end=(price_day(recs[-1]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                        auto_adjust=True, progress=False)["Close"]
    if close.index.tz is not None:
        close.index = close.index.tz_localize(None)
    return close


def report_sized(records):
    if len([r for r in records if r["date"] >= SIZED_START]) < 2:
        print(f"Risk-sized version: starts at the {SIZED_START} rebalance, no completed period yet.")
        return
    try:
        prices = download_prices(records)
        if prices.dropna(how="all").empty:
            raise ValueError("no prices returned")
    except Exception as e:
        print(f"Risk-sized version: not available, price download failed ({type(e).__name__}: {e})")
        return
    out = sized(records, lambda rec: volatility(prices, rec))
    print(f"Risk-sized vs plain long/short since {SIZED_START}: {total(out['sized']):+.1%} vs "
          f"{total(out['plain']):+.1%}. {verdict(out['sized'], out['plain'], NEEDED)}")


def suspect_moves(records):
    """Very large moves may be stock splits, which would make the result wrong."""
    out = []
    recs = from_start(records)
    for a, b in zip(recs[:-1], recs[1:]):
        ret = moves(a, b)
        out += [f"{a['date']} {t} {v:+.0%}" for t, v in ret[ret.abs() > 0.4].items()]
    return out


def verdict(book, bench, needed):
    """Is the book's return beyond what its link to the benchmark explains? (alpha t)"""
    n = len(book)
    if n < needed:
        return f"TOO EARLY ({n} of {needed} periods)"
    x = np.column_stack([np.ones(n), bench.to_numpy(float)])
    y = book.to_numpy(float)
    if np.allclose(bench, bench.iloc[0]):
        x = x[:, :1]
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    left = y - x @ coef
    se = np.sqrt(left @ left / (n - x.shape[1]) * np.linalg.inv(x.T @ x)[0, 0])
    t = coef[0] / se if se > 0 else np.inf * np.sign(coef[0])
    return f"{'PROMISING' if t >= T_NEEDED else 'NOT SHOWN'} (t = {t:+.2f}, needs {T_NEEDED})"


def load(path=None):
    if path:
        text = Path(path).read_text(encoding="utf-8")
    else:
        with urllib.request.urlopen(LOG_URL, timeout=60) as reply:
            text = reply.read().decode("utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def total(r):
    return (1 + r).prod() - 1


def main():
    records = load(sys.argv[1] if len(sys.argv) > 1 else None)
    ten, twenty = ten_day(records), twenty_day(records)
    print(f"Shadow forward test from {START}, {COST_BPS} bps cost. Latest log record: {records[-1]['date']}")
    if ten.empty:
        print("No completed period yet. The first one ends at the next rebalance.")
        return
    for note in suspect_moves(records):
        print(f"WARNING: check for a stock split: {note}")
    print(ten.to_string(formatters={c: ("{:+.2f}" if c == "rank_ic" else "{:+.1%}").format for c in ten.columns}))
    print(f"\nTotal: long/short {total(ten['long_short']):+.1%}, long only {total(ten['long_only']):+.1%}, "
          f"all stocks {total(ten['all_stocks']):+.1%}")
    print(f"Long only vs all stocks: {verdict(ten['long_only'], ten['all_stocks'], NEEDED)}")
    print(f"Long/short earns anything: {verdict(ten['long_short'], ten['all_stocks'], NEEDED)}")
    if len(twenty):
        print(f"20-day vs 10-day ({len(twenty)} blocks): {total(twenty['hold20']):+.1%} vs "
              f"{total(twenty['hold10']):+.1%}. "
              + verdict(twenty["hold20"] - twenty["hold10"], pd.Series(0.0, index=twenty.index), NEEDED // 2))
    report_sized(records)


if __name__ == "__main__":
    main()
