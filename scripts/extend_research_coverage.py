"""Build a versioned historical coverage supplement from approved local and public sources."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from emo_agent.dataset import sha256

ROOT = Path(__file__).resolve().parents[1]
INDEX_URL = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
SSE_CALENDAR = "https://www.sse.com.cn/disclosure/dealinstruc/closed/c/c_20251222_10802510.shtml"
INDEX_START = "2018-12-28"
OPTICAL_LAUNCH = "2023-10-31"
EARLY_CAL = "data/derived/heat_early_v1/market/calendar.csv"
RECENT_CAL = "data/input/market/trading_calendar.csv"
OLD_INDEX = "data/input/market/index_931723_full.csv"
OLD_BENCHMARK = "data/input/context/market_index_000985.csv"
CLOSED_2026 = [("2026-01-01", "2026-01-03"), ("2026-02-15", "2026-02-23"),
               ("2026-04-04", "2026-04-06"), ("2026-05-01", "2026-05-05"),
               ("2026-06-19", "2026-06-21"), ("2026-09-25", "2026-09-27"),
               ("2026-10-01", "2026-10-07")]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, default=str)
        handle.write("\n")


def digest(path):
    return {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha256(path)}


def index_response(code, through, dest):
    params = urlencode({"indexCode": code, "startDate": INDEX_START.replace("-", ""),
                        "endDate": through.replace("-", "")})
    url = INDEX_URL + "?" + params
    request = Request(url, headers={"Referer": "https://www.csindex.com.cn/"})
    with urlopen(request, timeout=25) as response:
        raw = response.read()
    result = json.loads(raw)
    require(result.get("success") and result.get("data"), f"Official response failed for {code}")
    frame = pd.DataFrame(result["data"])
    require(frame.indexCode.eq(code).all(), f"Unexpected codes in {code}")
    frame["date"] = pd.to_datetime(frame.tradeDate, format="%Y%m%d").dt.strftime("%Y-%m-%d")
    require(frame.date.is_unique and frame.date.is_monotonic_increasing and
            frame.close.gt(0).all() and np.isfinite(frame.close).all(), f"Invalid index rows for {code}")
    require(frame.date.iat[0] == INDEX_START and frame.date.iat[-1] == through,
            f"Incomplete response for {code}: {frame.date.iat[0]} to {frame.date.iat[-1]}")
    path = dest / f"{code}_csi_response.json"
    with path.open("xb") as out:
        out.write(raw)
    return frame.set_index("date"), {**digest(path), "url": url}


def matched_dates(new, local):
    frame = pd.read_csv(ROOT / local, dtype={"date": str})
    low, high = frame.date.min(), frame.date.max()
    high = min(high, new.index.max())
    low = max(low, new.index.min())
    shared = frame[frame.date.between(low, high)].set_index("date")
    require(len(shared) and set(shared.index) == set(new.loc[low:high].index), f"Calendar mismatch for {local}")
    return frame.set_index("date"), shared


def build_indexes(through, dest):
    benchmark, bench_ref = index_response("000985", through, dest)
    optics, optical_ref = index_response("931723", through, dest)
    days = benchmark.index
    require(days.equals(optics.index), "CSI index calendars disagree")
    dates_2026 = pd.bdate_range("2026-01-01", through)
    for first, last in CLOSED_2026:
        dates_2026 = dates_2026.difference(pd.date_range(first, last))
    if len(dates_2026):
        require(list(dates_2026.strftime("%Y-%m-%d")) == list(days[days >= "2026-01-01"]),
                "CSI 2026 sessions differ from SSE calendar")
    calendar_inputs = [ROOT / EARLY_CAL, ROOT / RECENT_CAL]
    for path in calendar_inputs:
        local = pd.Index(pd.read_csv(path, dtype={"date": str}).date)
        low, high = max(days.min(), local.min()), min(days.max(), local.max())
        require(set(local[(local >= low) & (local <= high)]) == set(days[(days >= low) & (days <= high)]),
                f"CSI sessions differ from {path.name}")

    old_benchmark, bench_shared = matched_dates(benchmark, OLD_BENCHMARK)
    old_benchmark = old_benchmark.loc[:through]
    difference = (bench_shared.close - benchmark.loc[bench_shared.index, "close"]).abs()
    require(difference.le(0.00501).all(), "Benchmark overlap exceeds half the official 0.01 precision")
    backfill = benchmark.loc[~days.isin(old_benchmark.index), ["close"]]
    pd.concat([old_benchmark[["close"]], backfill]).sort_index().to_csv(dest / "benchmark_000985.csv")

    old_optical, optical_shared = matched_dates(optics, OLD_INDEX)
    old_optical = old_optical.loc[:through]
    require((optical_shared.close - optics.loc[optical_shared.index, "close"]).abs().le(1e-8).all(),
            "Optical index close mismatch")
    require((optical_shared.amount_100m - optics.loc[optical_shared.index, "tradingValue"]).abs().le(1e-8).all(),
            "Optical index turnover mismatch")
    extra = optics.loc[~days.isin(old_optical.index), ["close", "changePct", "tradingValue"]].rename(
        columns={"changePct": "pct_chg", "tradingValue": "amount_100m"})
    require((extra.empty or extra.index.min() >= OPTICAL_LAUNCH) and np.isfinite(extra.amount_100m).all(),
            "New optics rows extend into the backtest or have invalid turnover")
    extra["source"] = "csindex_official"
    pd.concat([old_optical, extra]).sort_index().to_csv(dest / "index_931723.csv")
    pd.Series(days, name="date").to_csv(dest / "calendar.csv", index=False)
    return {
        "as_of": through,
        "fetched_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "benchmark_new_days": len(backfill),
        "benchmark_overlap": len(bench_shared),
        "benchmark_overlap_max_abs_difference": float(difference.max()),
        "optical_new_days": len(extra),
        "optical_overlap": len(optical_shared),
        "calendar_sessions_including_anchor": len(days),
        "sources": [bench_ref, optical_ref, {"url": SSE_CALENDAR},
                    *(digest(p) for p in [*calendar_inputs, ROOT / OLD_INDEX, ROOT / OLD_BENCHMARK])],
    }


def run_indexes(tag, through):
    target = ROOT / "data/derived" / tag
    target.mkdir(exist_ok=False)
    result = build_indexes(through, target)
    write_json(target / "index_verification.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--through", required=True, help="Last completed and officially published session")
    args = parser.parse_args()
    if not re.fullmatch(r"research_coverage_[a-z0-9_]+", args.version):
        parser.error("Use a new research_coverage_ version name")
    run_indexes(args.version, args.through)
