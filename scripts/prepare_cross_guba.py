# /// script
# requires-python = ">=3.13"
# dependencies = ["fastexcel==0.21.0", "polars==2.2.0"]
# ///
"""Convert the four audited GUBA archives to traced local Parquet partitions."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import fastexcel
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/derived/cross_industry_v1/guba"
COUNTS = ["Tpostnum", "Pospostnum", "Negpostnum", "Neupostnum"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "docs/data_manifest.json").read_text(encoding="utf-8-sig"))
    sources = [x for x in manifest["files"] if x["path"].startswith("data/raw/guba/")]
    if len(sources) != 4:
        raise ValueError("Expected four source archives")
    extract_archives(((ROOT / source["path"],source["sha256"]) for source in sources),OUT)


def extract_archives(sources, output):
    output.mkdir(parents=True,exist_ok=True)
    inventory = []
    for archive, expected_sha256 in sources:
        with archive.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
            if expected_sha256 is not None and digest != expected_sha256:
                raise ValueError(f"Source changed: {archive.name}")
        with ZipFile(archive) as bookset:
            for name in bookset.namelist():
                if not name.lower().endswith(".xlsx"):
                    continue
                key = len(inventory)
                columns = ["Scode", "Date", "Time", *COUNTS]
                sheet = fastexcel.read_excel(bookset.read(name))
                frame = sheet.load_sheet(0, use_columns=columns, dtypes="string").to_polars().slice(1)
                frame = frame.with_row_index("excel_row", offset=3).with_columns(
                    pl.lit(key).cast(pl.UInt8).alias("book_id"),
                    pl.col("Date").str.to_date("%Y-%m-%d"),
                    pl.col(COUNTS).cast(pl.Int64),
                )
                bad = frame.filter(pl.any_horizontal(pl.all().is_null()) |
                                   ~pl.col("Scode").str.contains(r"^\d{6}$") |
                                   (pl.min_horizontal(COUNTS) < 0) |
                                   (pl.col("Tpostnum") != pl.sum_horizontal(COUNTS[1:])))
                if len(bad):
                    raise ValueError(f"{name}: {len(bad)} invalid source rows")
                target = output / f"book_{key:02d}.parquet"
                tmp = target.with_suffix(".partial")
                frame.write_parquet(tmp)
                tmp.replace(target)
                inventory.append(dict(book_id=key, archive=archive.name, archive_sha256=digest,
                                      workbook=name, file=target.name, rows=len(frame)))
                print(key, len(frame), flush=True)
    tmp = output / "manifest.partial"
    tmp.write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(output / "manifest.json")


if __name__ == "__main__":
    main()
