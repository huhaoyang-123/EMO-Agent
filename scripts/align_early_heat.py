"""Assemble the early company/session panel from full-market GUBA and historical memberships."""
import hashlib
import json
from pathlib import Path

import duckdb
import pandas as pd

from emo_agent.dataset import assign_cutoffs, slot_bounds
from emo_agent.state_returns import active_grid

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT/"data/raw/heat_early_v1"
BASE = ROOT/"data/derived/heat_early_v1"
SW = ROOT/"data/raw/cross_industry_v1"
CONFIG = ROOT/"configs/heat_early_v1.json"


def membership(config):
    source = SW/"sws/StockClassifyUse_stock.xls"
    history = pd.read_excel(source,dtype={0:str,2:str})
    history.columns = ["code","effective","sector3","vendor_edit"]
    effective_day = history.effective.dt.normalize()
    before = history.effective.le(effective_day+pd.Timedelta(hours=16))
    history["in_date"] = effective_day.where(before,effective_day+pd.Timedelta(days=1))
    history = history.sort_values(["code","in_date"])
    if history.duplicated(["code","in_date"]).any():
        raise ValueError("Ambiguous historical sector entry")
    history["exit"] = history.groupby("code").in_date.shift(-1)
    listed = pd.read_csv(SW/"security_basic.csv",dtype=str)
    listed = listed[listed.type.eq("1") & listed.code.str.match(r"^(sh\.6|sz\.[03])")].copy()
    listed["code"] = listed.code.str[3:]
    for column in ("ipoDate","outDate"):
        listed[column] = pd.to_datetime(listed[column],errors="raise")
    assignments = history.merge(listed[["code","ipoDate","outDate"]],on="code",validate="many_to_one")
    assignments["in_date"] = assignments[["in_date","ipoDate"]].max(axis=1)
    assignments["out_date"] = assignments[["exit","outDate"]].min(axis=1)
    assignments["sector"] = assignments.sector3.str[:2].map(config["sectors"])
    choices = assignments.sector.notna() & assignments.in_date.le(config["last_price_day"])
    choices &= assignments.out_date.isna() | (assignments.out_date.gt(config["source_start"]) &
                                              assignments.out_date.gt(assignments.in_date))
    return assignments.loc[choices,["code","sector","in_date","out_date","sector3","effective"]]


def session_windows(calendar, config):
    labels = []
    for day in pd.date_range(config["source_start"],config["test_end"]):
        w = day.weekday()
        if w >= 5:
            slots = ["0:00-24:00"]
        elif w == 0:
            slots = ["0:00-9:00","9:00-15:00"]
        elif w == 4:
            slots = ["15:00-9:00","9:00-15:00","15:00-24:00"]
        else:
            slots = ["15:00-9:00","9:00-15:00"]
        labels.extend((day,slot) for slot in slots)
    slots = pd.DataFrame(labels,columns=["source_day","slot"])
    start,end = slot_bounds(slots.source_day,slots.slot)
    cutoffs = (calendar+pd.Timedelta(hours=16)).tz_localize("Asia/Shanghai")
    slots["cutoff"] = assign_cutoffs(end,cutoffs).dt.tz_localize(None)
    slots["end_at"] = end.dt.tz_localize(None)
    slots["hours"] = (end-start).dt.total_seconds()/3600
    slots["date"] = slots.cutoff.dt.normalize()
    return slots


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    config = json.loads(CONFIG.read_text(encoding="utf8"))
    guba_meta = BASE/"guba/manifest.json"
    market_meta = BASE/"market/manifest.json"
    guba = json.loads(guba_meta.read_text(encoding="utf8"))
    market = json.loads(market_meta.read_text(encoding="utf8"))
    inputs = [CONFIG,guba_meta,market_meta]
    for name,digest in {market["source"]:market["sha256"],
                        **{x["archive"]:x["archive_sha256"] for x in guba}}.items():
        path = RAW/name
        if sha256(path)!=digest:
            raise ValueError(f"Original archive changed: {name}")
        inputs.append(path)
    inputs.extend(BASE/"guba"/x["file"] for x in guba)
    inputs.extend(BASE/"market"/x["file"] for x in market["files"])
    calendar_path = BASE/"market/calendar.csv"
    calendar = pd.DatetimeIndex(pd.read_csv(calendar_path,parse_dates=["date"]).date,name="date")
    crosscheck = RAW/"calendar_baostock.csv"
    if crosscheck.is_file():
        reference = pd.read_csv(crosscheck,parse_dates=["date"]).date
        pd.testing.assert_index_equal(calendar,pd.DatetimeIndex(reference,name="date"))
        inputs.append(crosscheck)
    if not calendar.is_unique or not calendar.is_monotonic_increasing:
        raise ValueError("Malformed calendar")
    clock = calendar[calendar<=config["last_price_day"]]
    members = membership(config)
    grid = active_grid(members,clock)
    slots = session_windows(clock,config)
    stock = (BASE/"market/prices_*.parquet").as_posix()
    posts = (BASE/"guba/book_*.parquet").as_posix()
    out = BASE/"aligned_cutoff_fixed"
    out.mkdir(exist_ok=True)
    with duckdb.connect() as sql:
        sql.register("grid",grid)
        sql.register("slots",slots)
        sql.execute(f"CREATE VIEW g AS SELECT * FROM read_parquet('{posts}')")
        sql.execute(f"CREATE VIEW raw_prices AS SELECT * FROM read_parquet('{stock}')")
        checks = {
            "guba_duplicate_keys": "SELECT count(*)-count(DISTINCT (Scode,Date,Time)) FROM g",
            "price_duplicate_keys": "SELECT count(*)-count(DISTINCT (Stkcd,Trddt)) FROM raw_prices",
            "unknown_slots": """SELECT count(*) FROM g ANTI JOIN slots s ON g.Date=s.source_day::DATE AND g.Time=s.slot""",
            "late_input": "SELECT count(*) FROM slots WHERE end_at>cutoff",
            "price_invalid": """SELECT count(*) FROM raw_prices WHERE Dnshrtrd<0
                             OR (Dnshrtrd>0 AND (Adjprcnd<=0 OR Adjprcnd IS NULL OR NOT isfinite(Adjprcnd)))""",
            "missing_market_rows": """SELECT count(*) FROM grid g ANTI JOIN raw_prices p
                                     ON p.Stkcd=g.code AND p.Trddt=g.date::DATE""",
        }
        audit = {name:sql.execute(q).fetchone()[0] for name,q in checks.items()}
        print(audit,flush=True)
        if any(v for k,v in audit.items() if k!="missing_market_rows"):
            raise ValueError("Raw input failed alignment audit")
        sql.execute("""
            CREATE TABLE trace AS SELECT g.excel_row,g.Scode,g.Date AS source_date,g.Time,
                g.Tpostnum,g.Pospostnum,g.Negpostnum,g.Neupostnum,g.book_id,s.date AS date,s.hours,s.end_at FROM g
            JOIN slots s ON g.Date=s.source_day::DATE AND g.Time=s.slot
            JOIN grid u ON s.date=u.date AND g.Scode=u.code
        """)
        sql.execute("""
            CREATE TABLE sentiment AS WITH daily AS (
                SELECT date,Scode AS code,sum(Tpostnum) AS posts,sum(Pospostnum) AS pos,sum(Negpostnum) AS neg,
                       sum(hours) AS hours,max(end_at) AS latest
                FROM trace GROUP BY ALL),
            expected AS (SELECT date,sum(hours) AS expected_hours FROM slots WHERE date IS NOT NULL GROUP BY date)
            SELECT u.date,u.code,u.sector,d.posts,d.pos,d.neg,coalesce(d.hours,0) AS hours,e.expected_hours,d.latest
            FROM grid u JOIN expected e USING(date) LEFT JOIN daily d USING(date,code)
            WHERE u.date <= DATE '2022-12-30'
            ORDER BY code,date
        """)
        audit["post_cutoff_company_days"] = sql.execute("""
            SELECT count(*) FROM sentiment WHERE latest > date+INTERVAL 16 HOUR
        """).fetchone()[0]
        audit["excess_hours_company_days"] = sql.execute("""
            SELECT count(*) FROM sentiment WHERE hours > expected_hours
        """).fetchone()[0]
        if audit["post_cutoff_company_days"] or audit["excess_hours_company_days"]:
            raise ValueError("Company-day aggregation breaks cutoff or observed-hour bounds")
        sql.execute(f"COPY trace TO '{(out/'source_trace.parquet').as_posix()}'")
        sql.execute(f"COPY sentiment TO '{(out/'sentiment.parquet').as_posix()}'")
        sql.execute(f"""COPY (SELECT distinct Stkcd AS code,Trddt AS date,Adjprcnd,Dretnd,Dnshrtrd
                     FROM raw_prices JOIN (SELECT DISTINCT code FROM grid) u ON code=Stkcd
                     WHERE Trddt <= DATE '{config["last_price_day"]}' ORDER BY code,date)
                     TO '{(out/'prices.parquet').as_posix()}'""")
        coverage=sql.execute("""SELECT year(date) AS year,sector,count(*) AS expected,
                               count(posts) AS observed,count(DISTINCT code) AS companies
                               FROM sentiment GROUP BY ALL ORDER BY year,sector""").df()
        coverage.to_csv(out/"coverage.csv",index=False)
        audit["matched_intervals"] = sql.execute("SELECT count(*) FROM trace").fetchone()[0]
        audit["all_stock_post_rows"] = sql.execute("SELECT count(*) FROM g").fetchone()[0]
        audit["all_candidate_price_rows"] = sql.execute("SELECT count(*) FROM raw_prices").fetchone()[0]
    members.to_csv(out/"members.csv",index=False)
    pd.Series(clock,name="date").to_csv(out/"calendar.csv",index=False)
    inputs.extend([calendar_path,SW/"sws/StockClassifyUse_stock.xls",SW/"security_basic.csv"])
    manifest = dict(audit=audit,independent_calendar=crosscheck.is_file(),
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in inputs},
        artifacts={p.name:sha256(p) for p in sorted(out.iterdir()) if p.name!="manifest.json"})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    print(coverage.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
