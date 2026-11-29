"""Join local CSMAR exports, BaoStock status and the frozen industry/sentiment panel.

Run with: python -m uv run --locked --with duckdb==2.0.1 python scripts/build_cross_panel.py
Supply --prices followed by original CSV or ZIP files for full verification.
Use --with fastexcel==0.21.0 for ZIP exports containing XLSX workbooks.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

import duckdb
import numpy as np
import pandas as pd

from emo_agent.company import stock_history

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/derived/cross_industry_v1"
STATUS = ROOT / "data/raw/cross_industry_v1/baostock_status"
PRICE_FIELDS = ["Stkcd", "Trddt", "Adjprcnd", "Dretnd", "Clsprc", "Dnshrtrd",
                "Dsmvosd", "Dnvaltrd", "Markettype"]


def read_prices(files, codes, dates):
    keep = []
    inventory = []
    def read_csv(handle):
        for enc in ["utf-8-sig", "gb18030"]:
            handle.seek(0)
            try:
                headers = pd.read_csv(handle, encoding=enc, nrows=0).columns
                if not set(PRICE_FIELDS) <= set(headers):
                    return
                handle.seek(0)
                cols = [*PRICE_FIELDS, *(c for c in ["Trdsta"] if c in headers)]
                chunks = []
                for frame in pd.read_csv(handle, encoding=enc, dtype=str, usecols=cols, chunksize=150000):
                    code = frame.Stkcd.str.zfill(6)
                    frame = frame.assign(Stkcd=code).loc[code.isin(codes)].copy()
                    if len(frame):
                        frame["Trddt"] = pd.to_datetime(frame.Trddt, errors="raise").dt.strftime("%Y-%m-%d")
                        chunks.append(frame[frame.Trddt.between(dates[0], dates[-1])])
                keep.extend(chunks)
                return
            except UnicodeDecodeError:
                if enc == "gb18030":
                    raise

    def read_workbook(payload, name):
        import fastexcel

        reader = fastexcel.read_excel(payload)
        sheet = reader.load_sheet(0, use_columns=[*PRICE_FIELDS, "Trdsta"], dtypes="string")
        frame = sheet.to_pandas()
        codes_normalized = frame.Stkcd.str.zfill(6)
        selected = frame.loc[codes_normalized.isin(codes)].assign(Stkcd=codes_normalized)
        selected["Trddt"] = pd.to_datetime(selected.Trddt, errors="raise").dt.strftime("%Y-%m-%d")
        keep.append(selected[selected.Trddt.between(dates[0], dates[-1])])
        print(f"{name}: {len(frame)} source rows, {len(selected)} selected", flush=True)

    for file in files:
        with file.open("rb") as f:
            inventory.append({"name":file.name,"bytes":file.stat().st_size,"sha256":hashlib.file_digest(f,"sha256").hexdigest()})
        if file.suffix.lower() == ".zip":
            with ZipFile(file) as archive:
                for info in archive.infolist():
                    if info.filename.lower().endswith(".csv"):
                        with archive.open(info) as f:
                            read_csv(f)
                    elif info.filename.lower().endswith(".xlsx"):
                        read_workbook(archive.read(info), info.filename)
        else:
            with file.open("rb") as f:
                read_csv(f)
    if not keep:
        raise ValueError("No rows with the required CSMAR fields and frozen codes")
    data = pd.concat(keep, ignore_index=True)
    for field in set(data.columns) - {"Stkcd","Trddt"}:
        data[field] = pd.to_numeric(data[field],errors="raise")
    if data.duplicated(["Stkcd","Trddt"]).any():
        raise ValueError("Overlapping CSMAR input files or duplicate company-date keys")
    return data, inventory


def status_panel(codes):
    missing = [code for code in codes if not (STATUS / (code+".csv")).is_file()]
    if missing:
        raise ValueError(f"Missing {len(missing)} status files")
    status = pd.concat([pd.read_csv(STATUS / (code+".csv"), dtype={"code":str})
                        for code in sorted(codes)], ignore_index=True)
    status["code"] = status.code.str[3:]
    if status.duplicated(["code","date"]).any() or not status.tradestatus.isin([0,1]).all():
        raise ValueError("Invalid trading status")
    return status.rename(columns={"volume":"ref_volume", "close":"ref_close"})


def add_attention(panel, dates):
    parts = []
    for code, rows in panel.groupby("code",sort=True):
        grid = rows.set_index("date").reindex(dates)
        rate = grid.post_rate
        previous = rate.shift().rolling(20,min_periods=20).mean()
        grid["previous_post_rate"] = previous
        grid["log_post_rate"] = np.log1p(rate)
        grid["post_heat_20"] = grid.log_post_rate - np.log1p(previous)
        grid["sentiment_change_5"] = grid.net_sentiment - grid.net_sentiment.shift().rolling(5,min_periods=5).mean()
        parts.append(grid.loc[grid.code.notna()].rename_axis("date").reset_index())
    result = pd.concat(parts,ignore_index=True)
    train = result[result.date.between("2023-11-28","2024-12-31")]
    lo,hi = train.previous_post_rate.quantile([1/3,2/3])
    result["company_attention_band"] = pd.cut(result.previous_post_rate,[-np.inf,lo,hi,np.inf],
                                              labels=["low","medium","high"]).astype("string").fillna("unknown")
    return result,[float(lo),float(hi)]


def main(files):
    os.chdir(ROOT)
    dest = OUT / ("aligned" if files else "status_aligned")
    dest.mkdir(exist_ok=True)
    con = duckdb.connect()
    panel = con.execute("SELECT *,day::VARCHAR AS date FROM read_parquet('data/derived/cross_industry_v1/sentiment_panel.parquet')").df()
    calendar = pd.read_csv("data/input/market/trading_calendar.csv").date
    dates = calendar[calendar.between("2023-10-01","2026-07-07")].tolist()
    codes = set(pd.read_csv(OUT/"security_request.csv",dtype=str).code)
    status = status_panel(codes)
    inventory = []
    panel,bounds = add_attention(panel,dates)
    panel = panel.merge(status,on=["code","date"],how="left",validate="one_to_one")
    if files:
        legacy = pd.read_csv("data/input/market/stock_daily.csv", dtype={"Stkcd": str}, usecols=PRICE_FIELDS)
        prices, inventory = read_prices(files, codes | set(legacy.Stkcd), dates)
        missing = codes - set(prices.Stkcd)
        if missing:
            raise ValueError(f"CSMAR export is missing {len(missing)} selected stock codes")
        reference = prices.merge(legacy, on=["Stkcd", "Trddt"], suffixes=("_new", "_old"), validate="one_to_one")
        bridge = {}
        for field in PRICE_FIELDS[2:]:
            current = reference[field + "_new"]
            original = reference[field + "_old"]
            bridge[field] = int((~np.isclose(current, original, rtol=0, atol=1e-9, equal_nan=True)).sum())
        prices = prices[prices.Stkcd.isin(codes)]
        prices = prices.sort_values(["Stkcd","Trddt"])
        con.register("selected_prices", prices)
        con.execute(f"COPY selected_prices TO '{(dest/'selected_prices.parquet').as_posix()}'")
        market = stock_history(prices,dates,[1,5])
        panel = panel.merge(market,on=["code","date"],how="left",validate="one_to_one")
        # Explicit suspension at either endpoint always masks the price label.
        flags=status.set_index(["code","date"]).tradestatus
        for h in [1,5]:
            end=pd.MultiIndex.from_arrays([panel.code,panel[f"label_end_date_{h}"]])
            bad=panel.tradestatus.eq(0) | (flags.reindex(end).to_numpy()==0)
            panel.loc[bad,[f"target_{h}",f"return_forward_{h}"]]=np.nan
            panel[f"label_reason_{h}"] = np.select(
                [bad, panel[f"label_end_date_{h}"].isna(), panel[f"target_{h}"].isna()],
                ["suspended_endpoint", "end_outside_calendar", "missing_or_untraded_endpoint"], default="")
        valid = panel[panel.stock_traded.eq(True) & ~panel.tradestatus.eq(0)]
        sector = valid.groupby(["sector","date"]).Dretnd.agg(["mean","count"]).rename(columns={"mean":"industry_return_1","count":"industry_observed"})
        sector_parts=[]
        for sec,values in sector.groupby(level=0):
            grid=values.droplevel(0).reindex(dates)
            for h in [5,20]:
                grid[f"industry_return_{h}"]=(1+grid.industry_return_1).rolling(h).apply(np.prod,raw=True)-1
            grid["industry_volatility_20"]=grid.industry_return_1.rolling(20).std()
            grid["sector"]=sec
            sector_parts.append(grid.rename_axis("date").reset_index())
        panel=panel.merge(pd.concat(sector_parts),on=["sector","date"],how="left",validate="many_to_one")
        features=["stock_return_1","stock_return_5","stock_return_20","stock_volatility_5","stock_volatility_20",
                  "volume_heat_20","log_turnover","log_float_value","industry_return_1","industry_return_5",
                  "industry_return_20","industry_volatility_20"]
        panel["market_reason"] = np.select(
            [panel.tradestatus.eq(0), ~panel.stock_present.eq(True), ~panel.stock_traded.eq(True),
             ~panel[features].notna().all(axis=1)],
            ["suspended", "missing_price", "no_trade", "insufficient_history"], default="")
        panel["market_eligible"] = panel.market_reason.eq("")
        panel["industry_expected"] = panel.groupby(["sector", "date"]).code.transform("size")
    else:
        for h in [1,5]:
            panel[f"label_end_date_{h}"] = panel.date.map(dict(zip(dates,dates[h:])))
    panel=panel[panel.date>="2023-11-28"].copy()
    panel["quarter"]=panel.day.dt.to_period("Q").astype(str)
    panel["status_known"]=panel.tradestatus.notna()
    if files:
        panel["status_known"] |= panel.stock_traded.eq(True)
    panel["observed"]=panel.observed_slots.gt(0)
    panel["joint"]=panel.status_known & panel.observed
    panel["observed_zero"]=panel.total_posts.eq(0)
    if panel.duplicated(["code","date"]).any() or panel.latest_interval.gt(panel.cutoff_shanghai).any():
        raise ValueError("Nonunique rows or late sentiment")
    grouped=panel.groupby(["sector","sector_name","quarter"])
    metrics={"companies":("code","nunique"),"expected":("code","size"),"status_known":("status_known","sum"),
             "observed":("observed","sum"),"joint":("joint","sum"),"observed_zero":("observed_zero","sum")}
    if files:
        metrics.update(price_rows=("stock_present","sum"),eligible=("market_eligible","sum"),label_1=("target_1","count"),label_5=("target_5","count"))
    coverage=grouped.agg(**metrics)
    comparable=panel.joint & (panel.market_eligible & panel.target_5.notna() if files else True)
    coverage["comparable_companies"]=panel[comparable].groupby(["sector","sector_name","quarter"]).code.nunique()
    coverage["joint_fraction"]=coverage.joint/coverage.expected
    coverage.to_csv(dest/"coverage.csv")
    con.register("assembled",panel)
    con.execute(f"COPY (SELECT * FROM assembled ORDER BY date,code) TO '{(dest/'company_days.parquet').as_posix()}'")
    if files:
        folds=json.loads((ROOT/"configs/company_pilot_v1.json").read_text(encoding="utf-8"))["folds"]
        splits=[]
        for fold in folds:
            for h in [1,5]:
                end=f"label_end_date_{h}"
                ok=panel.market_eligible & panel[f"target_{h}"].notna()
                for stage,mask in [("train",(panel.date<=fold["train_end"])&(panel[end]<=fold["train_end"])),
                                   ("evaluation",panel.date.between(fold["train_end"],fold["evaluation_end"],inclusive="right")&(panel[end]<=fold["evaluation_end"]))]:
                    view=panel[ok & mask][["sector","code","date",end]].rename(columns={end:"label_end_date"})
                    splits.append(view.assign(fold=fold["name"],horizon=h,stage=stage))
        membership=pd.concat(splits,ignore_index=True)
        con.register("splits",membership)
        con.execute(f"COPY splits TO '{(dest/'split_membership.parquet').as_posix()}'")
    meta={"stage":"CSMAR price alignment" if files else "status and interval alignment only",
          "expected":len(panel),"known_status":int(panel.status_known.sum()),"joint":int(panel.joint.sum()),
          "training_attention_terciles":bounds,"csmar_inputs":inventory}
    if files:
        evaluations = coverage[coverage.index.get_level_values("quarter") >= "2025Q1"]
        meta.update(legacy_overlap_rows=len(reference), legacy_different_by_field=bridge,
                    price_rows=len(prices),
                    min_eval_companies=int(evaluations.comparable_companies.min()),
                    min_eval_joint_fraction=float(evaluations.joint_fraction.min()),
                    eligible=int(panel.market_eligible.sum()),
                    eligible_labels={str(h):int((panel.market_eligible & panel[f"target_{h}"].notna()).sum()) for h in [1,5]})
    (dest/"alignment.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(meta)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--prices",type=Path,nargs="+")
    main(parser.parse_args().prices)
