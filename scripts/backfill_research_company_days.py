"""Extend descriptive company-day coverage using the archived CSMAR and GUBA exports."""
import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from pyarrow.parquet import ParquetFile

from emo_agent.dataset import slot_bounds
from emo_agent.research.data import GUBA_COLUMNS, PANEL_COLUMNS, PRICE_COLUMNS
from extend_research_coverage import ROOT, digest, require, write_json

FROZEN = ROOT / "outputs/historical_expansion_20261203_v1"
RECENT = ROOT / "data/derived/cross_industry_v1"
OLD = ROOT / "data/derived/heat_early_v1"
RAW = ROOT / "data/raw"
SECURITIES = RAW / "cross_industry_v1/security_basic.csv"
MEMBERS = ROOT / "data/input/market/index_931723_members.csv"
PANEL = FROZEN / "company_days_candidate.parquet"
RECENT_PRICES = RECENT / "aligned/selected_prices.parquet"
SENTIMENT_COUNTS = ["Tpostnum", "Pospostnum", "Negpostnum", "Neupostnum"]
FIRST = "2023-01-03"
FIRST_RECENT = "2023-10-09"
LAST_EARLY = "2023-09-28"
LAST_SENTIMENT_REPAIR = "2023-11-30"


def frozen_pipeline():
    # The prior data rebuild ships the checked Excel readers with its local inputs.
    sys.path.append(str(FROZEN / "dependencies"))
    spec = importlib.util.spec_from_file_location("historic_panel_audit", FROZEN / "audit_panel.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def active_grid(pipeline, cal, members):
    directory = pd.read_csv(SECURITIES, dtype=str)
    directory = directory[directory.type.eq("1") & directory.code.str.match(r"^(sh\.6|sz\.[03])")].copy()
    directory.code = directory.code.str[3:]
    for col in ("ipoDate", "outDate"):
        directory[col] = pd.to_datetime(directory[col])
    snapshot = RAW / "cross_industry_v1/sws"
    history = pipeline.history(snapshot, directory[["code", "ipoDate", "outDate"]])
    grid = pipeline.expand(history, cal)
    require(not grid.duplicated(["date", "code"]).any(), "Overlapping historic SW membership")
    matches = grid[["date", "code"]].merge(members, on="code", how="inner", validate="many_to_many")
    overlap = matches[matches.date.ge(matches.in_date) &
                      (matches.out_date.isna() | matches.date.lt(matches.out_date))]
    return grid.merge(overlap[["date", "code"]].assign(excluded=True), on=["date", "code"],
                      how="left", validate="one_to_one").loc[lambda df: df.excluded.isna()].drop(columns="excluded")


def read_slots(base, first, last, codes, source_records):
    manifest_path = base / "guba/manifest.json"
    source_records.append(digest(manifest_path))
    payloads = []
    for piece in json.loads(manifest_path.read_text(encoding="utf-8")):
        if not re.search(str(first[:4]), piece["archive"]):
            continue
        path = manifest_path.parent / piece["file"]
        record = digest(path)
        require(ParquetFile(path).metadata.num_rows == piece["rows"], f"GUBA row count changed: {path}")
        source_records.append({**record, "archive": piece["archive"], "workbook": piece["workbook"],
                               "archive_sha256": piece["archive_sha256"], "book_id": piece["book_id"]})
        rows = pd.read_parquet(path, columns=["Scode", "Date", "Time", "book_id", "excel_row", *SENTIMENT_COUNTS])
        rows["Date"] = pd.to_datetime(rows.Date).dt.strftime("%Y-%m-%d")
        selection = rows[rows.Scode.isin(codes) & rows.Date.between(first, last)].copy()
        selection["book_origin"] = base.name
        payloads.append(selection)
    require(payloads, f"Missing GUBA source for {first}")
    return pd.concat(payloads, ignore_index=True)


def reconstruct_activity(pipeline, grid, calendar, dest, sources):
    start, end = "2022-11-01", LAST_SENTIMENT_REPAIR
    codes = set(grid.code)
    raw = pd.concat([read_slots(OLD, start, "2022-12-31", codes, sources),
                     read_slots(RECENT, "2023-01-01", end, codes, sources)], ignore_index=True).rename(
        columns={"Scode": "code", "Date": "source_date", "Time": "slot"})
    require(not raw.duplicated(["code", "source_date", "slot"]).any(), "Duplicate GUBA source windows")
    counts = raw[SENTIMENT_COUNTS]
    require(counts.notna().all().all() and counts.ge(0).all().all()
            and counts.Tpostnum.eq(counts[SENTIMENT_COUNTS[1:]].sum(axis=1)).all(), "Invalid GUBA counts")
    slots = pd.DataFrame([(day, shift) for day in pd.date_range(start, end) for shift in pipeline.SLOTS[day.weekday()]],
                         columns=["source_date", "slot"])
    bounds_start, bounds_end = slot_bounds(slots.source_date, slots.slot)
    slots["end_at"] = bounds_end.dt.tz_localize(None)
    slots["hours"] = (bounds_end - bounds_start).dt.total_seconds().div(3600).astype(int)
    days = calendar[(calendar >= start) & (calendar <= end)]
    positions = (days + pd.Timedelta(hours=16)).searchsorted(slots.end_at)
    slots["date"] = [days[i] if i < len(days) else pd.NaT for i in positions]
    slots["source_date"] = slots.source_date.dt.strftime("%Y-%m-%d")
    valid = slots.dropna(subset=["date"])
    expected = valid.groupby("date").agg(expected_slots=("slot", "size"), expected_hours=("hours", "sum"))
    matched = raw.merge(valid, on=["source_date", "slot"], how="inner", validate="many_to_one").merge(
        grid[["date", "code", "sector"]], on=["date", "code"], how="inner", validate="many_to_one")
    require(matched.end_at.le(matched.date + pd.Timedelta(hours=16)).all(), "GUBA row after closing cutoff")
    used = matched[matched.date.ge(FIRST)]
    used.to_parquet(dest / "guba_2023_trace.parquet", index=False)
    grouped = matched.groupby(["date", "code"]).agg(
        posts=("Tpostnum", "sum"), pos=("Pospostnum", "sum"), neg=("Negpostnum", "sum"),
        neutral=("Neupostnum", "sum"), observed_hours=("hours", "sum"), observed_slots=("slot", "size"))
    activity = grid[["date", "code"]].join(grouped, on=["date", "code"]).join(expected, on="date")
    require(activity.observed_hours.le(activity.expected_hours).where(activity.observed_hours.notna(), True).all(),
            "Observed GUBA hours exceed schedule")
    activity["day_number"] = days.get_indexer(activity.date)
    result = pipeline.add_attention(activity).loc[lambda f: f.date.ge(FIRST), ["date", "code", *GUBA_COLUMNS]]
    require(len(result) and result.posts.notna().any(), "No observed GUBA in 2023")
    return result, len(used)


def price_on_calendar(quotes, calendar):
    require(not quotes.duplicated(["date", "code"]).any(), "Duplicate CSMAR quote")
    next_session = pd.Series(calendar[1:], index=calendar[:-1])
    good = quotes.Dnshrtrd.gt(0) & quotes.Adjprcnd.gt(0)
    previous = quotes.loc[good, ["date", "code", "Adjprcnd"]].rename(columns={"Adjprcnd": "previous_close"})
    previous.date = previous.date.map(next_session)
    out = quotes.merge(previous.dropna(subset=["date"]), on=["date", "code"], how="left", validate="one_to_one")
    change = out.Adjprcnd.div(out.previous_close).sub(1).where(out.Dnshrtrd.gt(0))
    seam = out.date.eq(FIRST_RECENT)
    check = change.sub(out.Dretnd).abs().le(0.00005)
    out["stock_return_1"] = change.where(~seam | check)
    return out, {"seam_accepted": int((seam & check).sum()),
                 "seam_disagreement": int((seam & change.notna() & ~check).sum())}


def assemble(dest, through):
    require((dest / "index_verification.json").is_file(), "Prepare the verified index bundle first")
    require(not (dest / "company_days.parquet").exists(), "Supplement already exists")
    pipeline = frozen_pipeline()
    calendar = pd.DatetimeIndex(pd.read_csv(dest / "calendar.csv", parse_dates=["date"]).date)
    calendar = calendar[calendar <= pd.Timestamp(through)]
    require(calendar.is_unique and calendar.is_monotonic_increasing, "Invalid supplement calendar")
    members = pd.read_csv(MEMBERS, dtype={"stkcd": str}, parse_dates=["in_date", "out_date"]).rename(
        columns={"stkcd": "code"})
    activity_cal = calendar[(calendar >= "2022-11-01") & (calendar <= LAST_SENTIMENT_REPAIR)]
    grid = active_grid(pipeline, activity_cal, members)
    old = pd.read_parquet(PANEL, columns=list(PANEL_COLUMNS))
    old = old[old.date.le(through)].copy()
    early = grid[grid.date.between(FIRST, LAST_EARLY)]
    require(not early.empty, "Historic membership block missing")
    repair_grid = grid
    sources = [digest(path) for path in [SECURITIES, MEMBERS, PANEL, RECENT_PRICES, FROZEN / "audit_panel.py"]]
    activity, trace_rows = reconstruct_activity(pipeline, repair_grid, calendar, dest, sources)

    # January 2023 and the September/October seam both need a preceding CSMAR close.
    requested = calendar[calendar.to_series().between("2022-12-30", LAST_EARLY).to_numpy()]
    csmar_early, books = pipeline.raw_prices(RAW / "heat_early_v1",
                                              set(early.code) | set(repair_grid.code), requested.strftime("%Y-%m-%d"))
    early_archives = [item for item in pipeline.INVENTORY.values()
                      if item["file"].endswith(".zip")]
    sources.extend(early_archives)
    require(not any(pipeline.CHECKS.values()), "Frozen CSMAR or SW source checks failed")
    csmar_recent = pd.read_parquet(RECENT_PRICES, columns=["Stkcd", "Trddt", "Dretnd", *PRICE_COLUMNS])
    csmar_recent = csmar_recent[csmar_recent.Trddt.eq(FIRST_RECENT)].copy()
    csmar_recent["source_book"] = "aligned/selected_prices.parquet"
    csmar_recent["source_row"] = np.nan
    prices = pd.concat([csmar_early, csmar_recent], ignore_index=True).rename(
        columns={"Stkcd": "code", "Trddt": "date"})
    prices.date = pd.to_datetime(prices.date, format="%Y-%m-%d")
    prices, seam = price_on_calendar(prices, calendar)
    require(seam["seam_accepted"] > 300, f"Price archives do not reconcile: {seam}")
    prices.to_parquet(dest / "csmar_quote_bridge.parquet", index=False)
    additions = early.assign(era="early")
    additions = additions.merge(prices, on=["date", "code"], how="left", validate="one_to_one")
    additions["market_state"] = np.where(additions.Dnshrtrd.gt(0), "traded", "no_ohlcv_trade_status_unknown")
    new = additions.merge(activity, on=["date", "code"], how="left", validate="one_to_one")[list(PANEL_COLUMNS)]
    require(not new.set_index(["date", "code"]).index.isin(old.set_index(["date", "code"]).index).any(),
            "Supplement would overlap existing company-day keys")

    seam_rows = prices[prices.date.eq(FIRST_RECENT)][["date", "code", "stock_return_1"]].set_index(["date", "code"])
    seam_old = old.date.eq(FIRST_RECENT) & old.stock_return_1.isna()
    estimates = old.loc[seam_old].set_index(["date", "code"]).index.map(seam_rows.stock_return_1)
    old.loc[seam_old, "stock_return_1"] = estimates
    comparable = old.date.between(FIRST_RECENT, LAST_SENTIMENT_REPAIR)
    old_part = old.loc[comparable].set_index(["date", "code"])
    rederived = activity.set_index(["date", "code"]).reindex(old_part.index)
    # This first block had no presample history. Retain later original observations after reconciliation.
    stable = old_part.index.get_level_values("date") >= pd.Timestamp("2023-11-01")
    observed = stable & old_part.posts.notna() & rederived.posts.notna()
    require(old_part.posts[observed].eq(rederived.posts[observed]).all()
            and old_part.observed_hours[observed].eq(rederived.observed_hours[observed]).all(),
            "Recreated GUBA does not match the frozen overlapping report data")
    old.loc[comparable, list(GUBA_COLUMNS)] = rederived[list(GUBA_COLUMNS)].to_numpy()
    combined = pd.concat([old, new], ignore_index=True).sort_values(["date", "code"])
    require(not combined.duplicated(["date", "code"]).any(), "Duplicate company-day keys in final panel")
    for sector, rows in combined.groupby("sector"):
        market_days = set(rows.loc[rows.stock_return_1.notna(), "date"])
        require(set(calendar[(calendar >= FIRST) & (calendar <= through)]).issubset(market_days),
                f"Empty market session remains for {sector}")
    combined.to_parquet(dest / "company_days.parquet", index=False)
    pd.DataFrame(books).to_csv(dest / "early_workbook_inventory.csv", index=False)
    summary = {"archive_boundary": seam, "sentiment_overlap_rows": int(observed.sum()),
               "as_of": through, "new_rows": len(new), "new_2023_rows": len(early),
               "guba_source_rows_traced": trace_rows,
               "panel_company_days": len(combined), "sources": sources}
    write_json(dest / "company_day_verification.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "sources"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--through", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"research_coverage_[a-z0-9_]+", args.version):
        parser.error("Invalid coverage version")
    assemble(ROOT / "data/derived" / args.version, args.through)
