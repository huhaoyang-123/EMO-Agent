# /// script
# requires-python = ">=3.13"
# dependencies = ["baostock==0.9.4"]
# ///
"""Fetch unadjusted prices and explicit trading/suspension flags for source reconciliation."""
import csv
from pathlib import Path

import baostock as bs

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/derived/cross_industry_v1/security_request.csv"
OUT = ROOT / "data/raw/cross_industry_v1/baostock_status"
FIELDS = "date,code,tradestatus,volume,close"


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    with SRC.open(encoding="utf-8") as f:
        codes = sorted({r["code"] for r in csv.DictReader(f)})
    if bs.login().error_code != "0":
        raise RuntimeError("BaoStock login failed")
    try:
        for n, code in enumerate(codes, 1):
            target = OUT / (code + ".csv")
            if target.exists():
                continue
            symbol = ("sh." if code.startswith("6") else "sz.") + code
            query = bs.query_history_k_data_plus(symbol, FIELDS, start_date="2023-10-01",
                                                 end_date="2026-07-07", frequency="d", adjustflag="3")
            rows = []
            while query.error_code == "0" and query.next():
                rows.append(query.get_row_data())
            if query.error_code != "0":
                raise RuntimeError(f"{symbol}: {query.error_code}")
            with target.with_suffix(".partial").open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(query.fields)
                writer.writerows(rows)
            target.with_suffix(".partial").replace(target)
            if n % 25 == 0 or n == len(codes):
                print(n, "/", len(codes), flush=True)
    finally:
        bs.logout()


if __name__ == "__main__":
    main()
