"""
Step 1 of the fundamentals research: how much usable company-financial data does the
SEC actually have for our stocks, as it was known on each past date?

It does NOT train anything and does NOT touch the live system. It downloads from
SEC EDGAR, keeps a small local copy in data/edgar/ (no need to upload it) and prints
a coverage table. Point-in-time: a number counts only from the day it was FILED.

Run from the repo folder:   python research/edgar_coverage.py
The SEC asks for a contact email with every request; the script asks you for it.
"""
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
UNIVERSE = ROOT / "data" / "universe.txt"
CACHE = ROOT / "data" / "edgar"
REPORT = Path(__file__).resolve().parent / "edgar_coverage_results.txt"

# our name -> SEC tag names, best first (companies use different tags and change them)
CONCEPTS = {
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                "RevenuesNetOfInterestExpense"],
    "op_cash_flow": ["NetCashProvidedByUsedInOperatingActivities",
                     "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "assets": ["Assets"],
    "shares": ["EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding",
               "WeightedAverageNumberOfDilutedSharesOutstanding"],
}
FLOWS = {"net_income", "revenue", "op_cash_flow", "capex"}  # summed over 12 months
COLUMNS = ["concept", "priority", "start", "end", "filed", "val"]
YEARS = range(2018, 2025)
MAX_AGE_DAYS = 200
# Pass mark, fixed before seeing any result: share of stocks covered in EVERY year
PASS_MARK = {"net_income": 0.85, "equity": 0.85, "op_cash_flow": 0.85, "revenue": 0.80}


def rows_from_facts(facts):
    """Keep only the figures we need from one company's SEC 'companyfacts' reply."""
    rows = []
    tags = {**facts.get("facts", {}).get("dei", {}), **facts.get("facts", {}).get("us-gaap", {})}
    for name, candidates in CONCEPTS.items():
        for priority, tag in enumerate(candidates):
            for unit, items in tags.get(tag, {}).get("units", {}).items():
                if unit not in ("USD", "shares"):
                    continue
                rows += [(name, priority, f.get("start"), f["end"], f["filed"], f["val"]) for f in items]
    df = pd.DataFrame(rows, columns=COLUMNS)
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def known_on(df, day):
    """One row per period, using only what had been filed by `day`."""
    seen = df[df["filed"] <= day]
    seen = seen.sort_values(["priority", "filed"], ascending=[True, False])
    return seen.drop_duplicates(["start", "end"])


def instant_value(df, day):
    """Latest balance-sheet figure known on `day`, or None if missing or stale."""
    seen = known_on(df, day)
    if seen.empty:
        return None
    row = seen.loc[seen["end"].idxmax()]
    return None if (day - row["end"]).days > MAX_AGE_DAYS else row["val"]


def ttm_value(df, day):
    """Sum over the last twelve months as known on `day`, or None.

    Reports give either a full year or "year to date". For year to date:
    last full year + this year so far - the same months of last year.
    """
    seen = known_on(df, day).dropna(subset=["start"])
    if seen.empty:
        return None
    length = (seen["end"] - seen["start"]).dt.days
    end = seen["end"].max()
    if (day - end).days > MAX_AGE_DAYS:
        return None
    i = length[seen["end"] == end].idxmax()  # longest period ending then
    now, days = seen.loc[i], length.loc[i]
    if 350 <= days <= 380:
        return now["val"]
    year = pd.Timedelta(days=365)
    full = seen[length.between(350, 380) & ((seen["end"] - now["start"]).dt.days.abs() <= 10)]
    last = seen[((length - days).abs() <= 10) & ((seen["end"] - (end - year)).dt.days.abs() <= 10)]
    if full.empty or last.empty:
        return None
    return full["val"].iloc[0] + now["val"] - last["val"].iloc[0]


def fetch(session, url):
    time.sleep(0.15)  # stay well under the SEC limit of 10 requests a second
    reply = session.get(url, timeout=60)
    if reply.status_code == 404:
        return None
    if reply.status_code != 200:
        raise SystemExit(f"SEC refused the request (HTTP {reply.status_code}). "
                         "Check the email, wait 10 minutes, then run again.")
    return reply.json()


def download(tickers, session):
    """Save one small file per stock; stocks already saved are skipped."""
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tickers if not (CACHE / f"{t}.csv").exists()]
    if not todo:
        return []
    listing = fetch(session, "https://www.sec.gov/files/company_tickers.json")
    cik = {row["ticker"].upper(): row["cik_str"] for row in listing.values()}
    unknown = []
    for n, t in enumerate(todo, 1):
        facts = None
        if t in cik:
            facts = fetch(session, f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik[t]:010d}.json")
        if facts is None:
            unknown.append(t)
        else:
            rows_from_facts(facts).to_csv(CACHE / f"{t}.csv", index=False)
        if n % 25 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)} done", flush=True)
    return unknown


def coverage(tickers):
    """Share of stocks with each figure available, by year (average of quarter ends)."""
    days = [pd.Timestamp(year=y, month=m, day=d) for y in YEARS
            for m, d in ((3, 31), (6, 30), (9, 30), (12, 31))]
    hits = {(y, c): 0 for y in YEARS for c in CONCEPTS}
    for n, t in enumerate(tickers, 1):
        path = CACHE / f"{t}.csv"
        if path.exists():
            df = pd.read_csv(path, parse_dates=["start", "end", "filed"])
            for name in CONCEPTS:
                part = df[df["concept"] == name]
                value = ttm_value if name in FLOWS else instant_value
                for day in days:
                    if not part.empty and value(part, day) is not None:
                        hits[(day.year, name)] += 1
        if n % 100 == 0:
            print(f"  checked {n}/{len(tickers)}", flush=True)
    return pd.DataFrame({c: [hits[(y, c)] / (4 * len(tickers)) for y in YEARS] for c in CONCEPTS},
                        index=list(YEARS))


def main():
    import requests

    tickers = [t.strip().upper() for t in UNIVERSE.read_text().split() if t.strip().upper() != "SPY"]
    email = input("Your email (sent only to the SEC, not saved): ").strip()
    if "@" not in email:
        raise SystemExit("That does not look like an email address.")
    session = requests.Session()
    session.headers["User-Agent"] = f"Predictor research {email}"

    print(f"Downloading data for {len(tickers)} stocks (only the first time)...")
    unknown = download(tickers, session)
    print("Measuring coverage (a few minutes)...")
    table = coverage(tickers)

    missing = [t for t in tickers if not (CACHE / f"{t}.csv").exists()]
    lines = [f"SEC coverage for {len(tickers)} stocks (today's list, so survivorship bias applies).",
             f"Share of stocks with a figure filed by each quarter end and at most {MAX_AGE_DAYS} days old.",
             "", table.to_string(formatters={c: "{:.0%}".format for c in table.columns}), "",
             f"No SEC data at all: {len(missing)} {' '.join(missing[:30])}"]
    for name, mark in PASS_MARK.items():
        worst = table[name].min()
        lines.append(f"{name:<13} worst year {worst:.0%}, pass mark {mark:.0%}: {'PASS' if worst >= mark else 'FAIL'}")
    text = "\n".join(lines)
    print("\n" + text)
    REPORT.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {REPORT}")


if __name__ == "__main__":
    main()
