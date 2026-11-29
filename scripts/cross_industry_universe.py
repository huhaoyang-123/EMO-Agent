# /// script
# requires-python = ">=3.13"
# dependencies = ["baostock==0.9.4", "xlrd==2.0.2", "pandas>=2.2,<3"]
# ///
"""Build historical SW2021 membership from the vendor books and a dated listing directory."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/cross_industry_v1"
OUT = ROOT / "data/derived/cross_industry_v1"
SW_URL = "https://www.swsresearch.com/swindex/pdf/SwClass2021/"
FILES = ["StockClassifyUse_stock.xls", "SwClassCode_2021.xls"]


def fetch_missing():
    import baostock as bs
    for name in FILES:
        dest = RAW / "sws" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            with urlopen(SW_URL + name, timeout=30) as response:
                data = response.read()
            if not data.startswith(bytes.fromhex("D0CF11E0")):
                raise ValueError("Invalid vendor XLS")
            dest.write_bytes(data)
    basic = RAW / "security_basic.csv"
    if not basic.exists():
        if bs.login().error_code != "0":
            raise RuntimeError("BaoStock login failed")
        try:
            result = bs.query_stock_basic()
            rows = []
            while result.error_code == "0" and result.next():
                rows.append(result.get_row_data())
            if result.error_code != "0" or not rows:
                raise RuntimeError("Incomplete BaoStock security directory")
            pd.DataFrame(rows, columns=result.fields).to_csv(basic.with_suffix(".partial"), index=False)
            basic.with_suffix(".partial").replace(basic)
        finally:
            bs.logout()


def main():
    fetch_missing()
    OUT.mkdir(parents=True, exist_ok=True)
    history = pd.read_excel(RAW / "sws" / FILES[0], dtype={0: str, 2: str})
    history.columns = ["code", "effective_at", "sw3", "record_updated"]
    day = history.effective_at.dt.normalize()
    history["in_date"] = day + pd.to_timedelta(history.effective_at.gt(day + pd.Timedelta(hours=16)).astype(int), unit="D")
    history = history.sort_values(["code", "in_date"])
    if history.duplicated(["code", "in_date"]).any():
        raise ValueError("Multiple effective classifications on one day")
    history["next_date"] = history.groupby("code").in_date.shift(-1)
    book = pd.read_excel(RAW / "sws" / FILES[1], dtype={0: str})
    book.columns = ["sw3", "sector_name", "l2", "l3"]
    basic = pd.read_csv(RAW / "security_basic.csv", dtype=str)
    basic = basic[basic.type.eq("1") & basic.code.str.match(r"^(sh\.6|sz\.[03])")].copy()
    basic["code"] = basic.code.str[3:]
    for field in ["ipoDate", "outDate"]:
        basic[field] = pd.to_datetime(basic[field], errors="raise")
    if basic.ipoDate.isna().any() or basic.code.duplicated().any():
        raise ValueError("Invalid security directory")
    table = history.merge(basic[["code", "ipoDate", "outDate"]], on="code", validate="many_to_one")
    table["in_date"] = table[["in_date", "ipoDate"]].max(axis=1)
    table["out_date"] = table[["next_date", "outDate"]].min(axis=1)
    table = table[(table.in_date <= "2026-06-30") &
                  (table.out_date.isna() | (table.out_date > table.in_date) & (table.out_date > "2023-10-01"))]
    table = table.merge(book[["sw3", "sector_name"]], how="left", on="sw3", validate="many_to_one")
    # Map by the official L1 name, not by assuming all legacy subcodes share its prefix.
    top = book[book.l2.isna() & book.l3.isna()][["sw3", "sector_name"]].rename(columns={"sw3": "sector"})
    table = table.merge(top, how="left", on="sector_name", validate="many_to_one")
    unknown = table[table.sector.isna()]
    unknown.to_csv(OUT / "unmapped_intervals.csv", index=False)
    table = table[table.sector.notna()]
    table.to_csv(OUT / "industry_intervals.csv", index=False)
    basic.to_csv(OUT / "listing_directory.csv", index=False)
    paths = [RAW / "sws" / f for f in FILES] + [RAW / "security_basic.csv"]
    manifest = {"sw_history_url": SW_URL + FILES[0], "sw_dictionary_url": SW_URL + FILES[1],
                "security_source": "BaoStock query_stock_basic", "listing_end": "outDate exclusive",
                "membership_availability": "SW effective timestamp; first publication unverified",
                "use": "local research snapshot; redistribution permission not established",
                "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                "mapped_intervals": len(table), "mapped_companies": table.code.nunique(),
                "unmapped_intervals": len(unknown), "directory_codes": len(basic)}
    (OUT / "universe_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
