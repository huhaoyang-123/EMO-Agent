"""Extract 2019–2022 GUBA and CSMAR snapshots into separate, traced partitions."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import fastexcel
import pandas as pd
import polars as pl

from prepare_cross_guba import extract_archives

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT/"data/raw/heat_early_v1"
OUT = ROOT/"data/derived/heat_early_v1"
HISTORY = ROOT/"data/raw/cross_industry_v1/sws/StockClassifyUse_stock.xls"
FIELDS = ["Stkcd","Trddt","Adjprcnd","Dretnd","Dnshrtrd","Markettype"]


def guba():
    files = sorted(RAW.glob("*股吧*zip"))
    if len(files)!=4:
        raise ValueError("Expected four yearly GUBA archives")
    extract_archives(((path,None) for path in files),OUT/"guba")


def prices():
    source, = (p for p in RAW.glob("*.zip") if "201318741" in p.name)
    history = pd.read_excel(HISTORY,dtype={0:str,2:str})
    codes = history.loc[history.iloc[:,2].str.startswith(("28","33","48")),history.columns[0]].unique()
    dates, files = set(), []
    output = OUT/"market"
    output.mkdir(exist_ok=True,parents=True)
    with ZipFile(source) as archive:
        for name in archive.namelist():
            if not name.lower().endswith(".xlsx"):
                continue
            reader = fastexcel.read_excel(archive.read(name))
            table = reader.load_sheet(0,use_columns=FIELDS,dtypes="string").to_polars()
            codes_valid = table["Stkcd"].str.contains(r"^\d{6}$").fill_null(False)
            # The Excel export has header, translated label and unit rows.
            if codes_valid[:2].any() or not codes_valid[2:].all():
                raise ValueError(f"Unexpected stock code layout: {name}")
            table = table.slice(2).with_row_index("excel_row",offset=4).with_columns(
                pl.col("Trddt").str.to_date("%Y-%m-%d"),
                pl.col("Markettype").cast(pl.Int64),
                pl.lit(len(files)).alias("book_id"),
            ).filter(pl.col("Markettype").is_in([1,4,16,32]))
            dates.update(table["Trddt"].unique().to_list())
            selected = table.filter(pl.col("Stkcd").is_in(codes.tolist())).with_columns(
                pl.col("Adjprcnd","Dretnd").cast(pl.Float64),
                pl.col("Dnshrtrd").cast(pl.Int64),
            )
            fname = f"prices_{len(files):02d}.parquet"
            selected.write_parquet(output/fname)
            files.append(dict(workbook=name,file=fname,sh_sz_a_rows=len(table),candidate_rows=len(selected)))
            print(name,len(table),len(selected),flush=True)
    pd.Series(sorted(dates),name="date").to_csv(output/"calendar.csv",index=False)
    with source.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    (output/"manifest.json").write_text(json.dumps(dict(source=source.name,sha256=digest,files=files),
                                                ensure_ascii=False,indent=2),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind",choices=["guba","prices"])
    args=parser.parse_args()
    (guba if args.kind=="guba" else prices)()
