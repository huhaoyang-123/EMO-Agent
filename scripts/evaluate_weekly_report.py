"""Score the frozen weekly report pilot with a separate CSV oracle and live A/B calls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date, timedelta
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter
from types import SimpleNamespace

from emo_agent.agent.client import create_client, deepseek_settings
from emo_agent.agent.orchestrator import ask
from emo_agent.agent.registry import ToolRegistry
from emo_agent.agent.weekly_report import ask_weekly_report
from emo_agent.analysis.loader import config_at, load_analysis_data
from emo_agent.analysis.weekly import WEEKLY_NAME, build_sector_weekly_review
from emo_agent.dataset import git_revision, sha256

ROOT = Path(__file__).resolve().parents[1]
DEMO = ("2025-07-14", "2025-07-18")
EDGES = [("2026-07-27", "2026-07-31"), ("2025-10-03", "2025-10-05"), ("2027-01-11", "2027-01-15")]


def sample():
    dates = []
    for year, months in [(2025, range(1, 13)), (2026, range(1, 7))]:
        for month in months:
            anchor = date(year, month, 8)
            first = anchor + timedelta(days=(-anchor.weekday()) % 7)
            dates.append((first.isoformat(), (first + timedelta(days=4)).isoformat()))
    return [pair for pair in dates if pair != DEMO]


def read_sources(sources):
    result = {}
    for key in ("index_prices", "market_prices", "context_daily", "index_daily", "company_daily"):
        with (ROOT / sources[key]).open(encoding="utf-8-sig", newline="") as file:
            result[key] = list(csv.DictReader(file))
    return result


def _value(row, key):
    text = row.get(key, "")
    return float(text) if text and text.lower() not in ("nan", "na") else None


def expected(raw, window):
    """Use a direct close-to-close calculation and Python row scan, independent of pandas."""
    start, end = window
    closes = {row["date"]: float(row["close"]) for row in raw["index_prices"]}
    benchmark = {row["date"]: float(row["close"]) for row in raw["market_prices"]}
    breadth = {row["date"]: row for row in raw["context_daily"]}
    sentiment = {row["date"]: row for row in raw["index_daily"]}
    days = sorted(day for day in closes if start <= day <= end)
    anchor = max((day for day in closes if day < start), default=None)
    previous, daily, candidates, observed = anchor, [], [], 0
    for day in days:
        up = _value(breadth.get(day, {}), "breadth_up")
        n = _value(breadth.get(day, {}), "breadth_n")
        sector_daily = closes[day] / closes[previous] - 1 if previous else None
        wide_daily = benchmark[day] / benchmark[previous] - 1 if day in benchmark and previous in benchmark else None
        same = {
            "date": day, "sector_return": sector_daily, "benchmark_return": wide_daily,
            "relative_return": sector_daily - wide_daily if sector_daily is not None and wide_daily is not None else None,
            "breadth_up": up, "breadth_n": n,
        }
        daily.append(same)
        heat = _value(sentiment.get(day, {}), "post_heat_20")
        signal = _value(sentiment.get(day, {}), "net_sentiment")
        if heat is not None and signal is not None and up is not None:
            observed += 1
            if heat > 0 and same["relative_return"] is not None and (
                    (signal > 0 and up <= .4) or (signal < 0 and up >= .6)):
                candidates.append((day, heat, signal))
        previous = day
    common = [row for row in daily if row["relative_return"] is not None]
    coverage = {"price_days": len(days), "common_days": len(common),
                "breadth_days": sum(row["breadth_up"] is not None for row in daily)}
    main = max(common, key=lambda row: abs(row["relative_return"]), default=None)
    lead_date = main["date"] if main else None
    market = {"sector": None, "benchmark": None, "relative": None}
    if days and len(days) == len(common):
        a, b = closes[days[-1]] / closes[anchor] - 1, benchmark[days[-1]] / benchmark[anchor] - 1
        market = {"sector": a, "benchmark": b, "relative": a - b}
    options = [row for row in candidates if row[0] != lead_date]
    lead = None
    if options:
        day, _, direction = sorted(options, key=lambda row: (-row[1], row[0]))[0]
        members = [row for row in raw["company_daily"] if row["date"] == day and row["member_at_cutoff"] == "True"]
        eligible = [(heat, stance) for row in members
                    if (heat := _value(row, "post_heat_20")) is not None
                    if (stance := _value(row, "net_sentiment")) is not None]
        hot = [stance for heat, stance in eligible if heat > 0]
        aligned = sum((stance > 0) if direction > 0 else (stance < 0) for stance in hot)
        passes = len(eligible) >= 20 and len(eligible) * 5 >= len(members) * 3
        broad = len(hot) * 3 >= len(eligible)
        directional = aligned * 5 >= len(hot) * 3
        lead = {"date": day, "member_count": len(members), "available": len(eligible),
                "heated": len(hot), "aligned": aligned, "coverage_pass": passes, "breadth_pass": broad,
                "direction_pass": directional, "confirmed": passes and broad and directional}
    return {
        "requested": list(window), "actual": [days[0], days[-1]] if days else None,
        "coverage": coverage, "market": market, "key_day": main, "daily": daily,
        "attention": {"observed_days": observed, "candidates": len(candidates),
                      "overlaps_headline": any(row[0] == lead_date for row in candidates), "lead": lead},
    }


def equal(a, b, tolerance=1e-10):
    return abs(a - b) <= tolerance if isinstance(a, (float, int)) and isinstance(b, (float, int)) else a == b


def market_checks(result, truth, sources):
    dates = result["requested"] == truth["requested"] and result["actual"] == truth["actual"]
    coverage = result["coverage"] == truth["coverage"]
    market = all(equal(result["market"][key], value) for key, value in truth["market"].items())
    days = len(result["daily"]) == len(truth["daily"]) and all(
        all(equal(row[key][:10] if key == "date" else row[key], val) for key, val in reference.items())
        for row, reference in zip(result["daily"], truth["daily"]))
    a, b = result["key_day"], truth["key_day"]
    key = (a is None and b is None) or (
        a is not None and b is not None and all(
            equal(a[key][:10] if key == "date" else a[key], val) for key, val in b.items()))
    citation = all(result["sources"].get(name) == sources[name]
                   for name in ("index_prices", "market_prices", "context_daily"))
    empty = truth["actual"] is not None or bool(result["notices"])
    return dict(dates=dates, coverage=coverage, market=market, key_day=key,
                daily=days, sources=citation, missing=empty)


def baseline_checks(results, truth, sources):
    results = [row for row in results if row["tool"] == "get_market_overview" and
               "error" not in row and row["requested_period"] == truth["requested"]]
    if not results:
        return dict(dates=False, coverage=False, market=False, key_day=False, sources=False, missing=False)
    row = results[0]
    market = truth["market"]
    a, b = row["index_metrics"]["period_return"], row["broad_market_metrics"]["period_return"]
    relative = a - b if a is not None and b is not None else None
    # Grant the difference when its two card components are correct, even though it is computed manually.
    prices = all(equal(actual, market[key], tolerance=.00005)
                 for key, actual in (("sector", a), ("benchmark", b), ("relative", relative)))
    coverage = (row["observations"] == truth["coverage"]["price_days"] and
                row["breadth_observations"] == truth["coverage"]["breadth_days"])
    # Legacy overview lacks daily benchmark returns and breadth alongside its index series.
    factual_day = truth["key_day"] is None
    cited = {sources[name] for name in ("index_prices", "market_prices", "context_daily")}
    return dict(dates=row["actual_period"] == truth["actual"], coverage=coverage, market=prices,
                key_day=factual_day, sources=cited <= set(row["sources"]),
                missing=truth["actual"] is not None or bool(row["warnings"]))


class Meter:
    def __init__(self, client):
        self.provider = client
        self.chat = SimpleNamespace(completions=self)
        self.calls = []

    def create(self, **params):
        response = self.provider.chat.completions.create(**params, temperature=0)
        msg = response.choices[0].message
        self.calls.append({"model": response.model,
                           "usage": response.usage.model_dump() if response.usage else {},
                           "response_text": msg.content,
                           "calls": [call.model_dump() for call in msg.tool_calls or []]})
        return response


def live_pair(index, window, data, cfg, key, model, truth, out):
    order = ("A", "B") if index % 2 == 0 else ("B", "A")
    question = (f"请为行业周报复盘 {window[0]} 至 {window[1]} 的中证光通信主题指数 931723。"
                "给出实际覆盖、周收益及相对中证全指的差，找出与中证全指日收益差绝对值最大的交易日，"
                "核对当天两者涨跌与成分股上涨广度。注明缺失和来源。周收益纳入窗口起点前一交易日收盘。")
    result = {}
    for arm in order:
        start = perf_counter()
        registry = ToolRegistry(data, ROOT)
        with create_client(cfg, api_key=key) as client:
            observed = Meter(client)
            answer = (ask if arm == "A" else ask_weekly_report)(
                question, registry, observed, cfg, model=model)
        latency = perf_counter() - start
        if arm == "A":
            checks = baseline_checks(answer.results, truth, data.sources)
        else:
            tool = next((row for row in reversed(answer.results) if row["tool"] == WEEKLY_NAME and
                         "error" not in row), None)
            checks = market_checks(tool, truth, data.sources) if tool else {"report_available": False}
            checks["rendered"] = answer.text.startswith("##")
        result[arm] = {"seconds": latency, "checks": checks, "pass": all(checks.values()),
                       "tool_count": len(answer.results), "api_count": len(observed.calls),
                       "tokens": sum(item["usage"].get("total_tokens", 0) for item in observed.calls),
                       "answer": answer.text, "results": answer.results, "trace": observed.calls}
    pair = {"window": window, "order": order, "arms": result}
    write(out / f"pair-{index + 1:02d}.json", pair)
    print(f"live pair {index + 1}/9 A={result['A']['pass']} B={result['B']['pass']}", flush=True)
    return pair


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def evaluate(cfg, data, out, live):
    ordinary = sample()
    snapshots = read_sources(data.sources)
    truth = {window: expected(snapshots, window) for window in ordinary + EDGES + [DEMO]}
    comparisons = []
    for window in ordinary + EDGES:
        a, b, reference = (build_sector_weekly_review(data, *window, include_sentiment=False),
                           build_sector_weekly_review(data, *window, include_sentiment=True), truth[window])
        before, after = dict(a), dict(b)
        del after["attention"]
        after["sources"] = {key: val for key, val in after["sources"].items() if key in before["sources"]}
        assert before == after, window
        assert all(market_checks(a, reference, data.sources).values()), window
        info = b["attention"]
        expected_info = reference["attention"]
        assert all(equal(info[key], expected_info[key]) for key in info if key != "lead"), window
        if expected_info["lead"] is not None:
            assert all(info["lead"][key] == value for key, value in expected_info["lead"].items()), window
        else:
            assert info["lead"] is None, window
        comparisons.append({"window": window, "ordinary": window in ordinary, **info,
                            "market_focus_date": (a["key_day"] or {}).get("date"), "facts_preserved": True})
    observed = [item for item in comparisons if item["ordinary"] and item["observed_days"]]
    nominated = [item for item in observed if item["lead"]]
    confirmed = [item for item in nominated if item["lead"]["confirmed"]]
    result = {"ordinary_weeks": len(ordinary), "boundary_cases": len(EDGES),
              "offline_market_contract_passed": len(comparisons),
              "sentiment": {"observed_weeks": len(observed), "nominated_weeks": len(nominated),
                            "confirmed_weeks": len(confirmed),
                            "overlapping_headline_weeks": sum(item["overlaps_headline"] for item in observed),
                            "default_gate": bool(observed and nominated and
                                                 len(confirmed) * 3 >= len(observed) and
                                                 len(confirmed) * 3 >= len(nominated) * 2)}}
    write(out / "attention-comparison.json", comparisons)
    write(out / "demo-evidence.json", build_sector_weekly_review(data, *DEMO, include_sentiment=True))
    write(out / "reference.json", list(truth.values()))
    write(out / "summary.json", result)
    if not live:
        return result
    key, model = deepseek_settings(ROOT)
    if not key:
        raise ValueError("DeepSeek 本地密钥未配置。")
    live_cases = ordinary[::3] + EDGES
    with ThreadPoolExecutor(max_workers=3) as pool:
        work = [pool.submit(live_pair, i, window, data, cfg, key, model, truth[window], out)
                for i, window in enumerate(live_cases)]
        pairs = [job.result() for job in work]
    result["live"] = {arm: {"passed": sum(p["arms"][arm]["pass"] for p in pairs),
                            "median_seconds": median(p["arms"][arm]["seconds"] for p in pairs),
                            "median_tools": median(p["arms"][arm]["tool_count"] for p in pairs),
                            "median_tokens": median(p["arms"][arm]["tokens"] for p in pairs)}
                      for arm in ("A", "B")}
    result["live"].update({"n": len(pairs), "new_pass": sum(p["arms"]["B"]["pass"] and not p["arms"]["A"]["pass"] for p in pairs),
                           "new_failure": sum(p["arms"]["A"]["pass"] and not p["arms"]["B"]["pass"] for p in pairs)})
    write(out / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_id):
        parser.error("invalid run id")
    out = ROOT / "outputs" / args.run_id
    out.mkdir(exist_ok=False)
    cfg = config_at(ROOT)
    data = load_analysis_data(ROOT)
    write(out / "manifest.json", {"code_commit": git_revision(ROOT), "live": args.live, "tool_budget": cfg["max_tool_calls"],
                                  "inputs": {value: sha256(ROOT / value) for value in data.sources.values()}})
    print(json.dumps(evaluate(cfg, data, out, args.live), ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
