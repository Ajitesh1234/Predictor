"""
Research helper: download each stock's sector and save data/sectors.csv.

Source: the S&P 500 table on Wikipedia (GICS sector). It reflects TODAY'S
membership, so stocks that have since left the index get no sector and are
left out of the sector tests. Run once, locally. Needs internet and lxml:
    pip install lxml
    python research/fetch_sectors.py
It only writes data/sectors.csv, a small local file that does not need uploading.
"""
import io
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def parse_sector_table(html: str) -> pd.DataFrame:
    """Return DataFrame[ticker, sector] with Yahoo-style tickers (BRK-B, not BRK.B)."""
    for table in pd.read_html(io.StringIO(html)):
        if {"Symbol", "GICS Sector"}.issubset(table.columns):
            out = pd.DataFrame({
                "ticker": table["Symbol"].astype(str).str.strip().str.replace(".", "-", regex=False),
                "sector": table["GICS Sector"].astype(str).str.strip(),
            })
            return out.drop_duplicates("ticker")
    raise RuntimeError("Could not find a table with 'Symbol' and 'GICS Sector' columns.")


def main():
    universe = [l.strip() for l in (ROOT / "data" / "universe.txt").read_text().splitlines() if l.strip()]
    universe = [t for t in universe if t != "SPY"]

    resp = requests.get(URL, headers={"User-Agent": "Mozilla/5.0 (personal research script)"}, timeout=30)
    resp.raise_for_status()
    table = parse_sector_table(resp.text)

    out = table[table["ticker"].isin(universe)].sort_values("ticker")
    coverage = len(out) / len(universe)
    print(f"Universe stocks: {len(universe)} | with a sector: {len(out)} ({coverage:.0%})")
    print(out["sector"].value_counts().to_string())
    missing = sorted(set(universe) - set(out["ticker"]))
    print(f"\nNo sector found for {len(missing)} stocks (left out of sector tests): {missing[:30]}")

    if coverage < 0.80 or out["sector"].nunique() < 8:
        raise SystemExit("Coverage looks wrong (page layout may have changed). Nothing saved.")
    path = ROOT / "data" / "sectors.csv"
    out.to_csv(path, index=False)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
