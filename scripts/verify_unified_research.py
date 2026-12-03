"""Verify and export the local four-industry demo without touching historical outputs."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from emo_agent.agent.client import create_client, deepseek_settings
from emo_agent.analysis.loader import config_at
from emo_agent.audit import audit_project
from emo_agent.research.data import COMPANY_COLUMNS, IndustryStore
from emo_agent.research.tools import ResearchTools
from emo_agent.research.workflow import answer

FIRST, LAST = "2025-07-14", "2025-07-18"
LABELS = {"optical": "光通信", "auto": "汽车", "appliance": "家用电器", "bank": "银行"}
SECTORS = {"auto": "280000", "appliance": "330000", "bank": "480000"}
FORWARD_COLUMN = re.compile(r"(?:target|return_forward|label_end_date|eligible|reason)_[15]")


def _market_reference(root):
    cal = pd.read_csv(root / "data/input/market/trading_calendar.csv").date
    dates = cal[cal.between(FIRST, LAST)].tolist()
    before = cal[cal.lt(FIRST)].iloc[-1]
    days = [before, *dates]
    index = pd.read_csv(root / "data/input/market/index_931723_full.csv", usecols=["date", "close"])
    benchmark = pd.read_csv(root / "data/input/context/market_index_000985.csv").set_index("date").close
    optical = pd.read_csv(root / "data/input/market/stock_daily.csv", dtype={"Stkcd": str},
                          usecols=["Stkcd", "Trddt", "Adjprcnd", "Dnshrtrd", "Markettype"])
    optical = optical[optical.Markettype.isin([1, 4, 16, 32]) & optical.Trddt.isin(days)]
    history = pd.read_csv(root / "data/input/market/index_931723_members.csv", dtype={"stkcd": str})
    optical_codes = optical.Stkcd.unique()
    wide = pd.read_parquet(root / "outputs/historical_expansion_20261203_v1/company_days_candidate.parquet",
                           columns=["date", "code", "sector", "Adjprcnd", "Dnshrtrd"])
    wide = wide[wide.date.between(before, LAST)].assign(date=lambda df: df.date.dt.strftime("%Y-%m-%d"))
    result = {}

    def price(table):
        return table.pivot(index="date", columns="code", values="Adjprcnd").reindex(days)

    for industry in LABELS:
        if industry == "optical":
            raw = optical.rename(columns={"Stkcd": "code", "Trddt": "date"})
            members = {day: history.loc[(history.in_date <= day) & (history.out_date.isna() | (history.out_date > day))
                                        & history.stkcd.isin(optical_codes), "stkcd"].tolist() for day in dates}
        else:
            raw = wide
            members = {day: wide.loc[(wide.date == day) & (wide.sector == SECTORS[industry]), "code"].tolist()
                       for day in dates}
        matrix = price(raw.assign(Adjprcnd=lambda df: df.Adjprcnd.where(df.Dnshrtrd.gt(0))))
        changes = matrix / matrix.shift() - 1
        points = {}
        for day, codes in members.items():
            valid = changes.loc[day, codes].dropna()
            assert len(valid) >= 2 and len(valid) / len(codes) >= .8
            points[day] = {"return_1": float(valid.mean()),
                           "breadth_up": float((valid > 0).sum() / len(valid)),
                           "flat": int((valid == 0).sum()),
                           "return_n": len(valid), "expected": len(codes)}
        result[industry] = {"points": points,
                            "equal_weight": float(np.prod([1 + v["return_1"] for v in points.values()]) - 1)}
    px = index.set_index("date").close
    result["official"] = float(px.loc[LAST] / px.loc[before] - 1)
    result["benchmark"] = float(benchmark.loc[LAST] / benchmark.loc[before] - 1)
    return result


def _tool(report, name):
    return next(e["result"] for e in report["evidence"] if e["result"]["tool"] == name)


def _check_results(report, ref, industry):
    assert report["status"] in {"ok", "partial"}
    assert len(report["evidence"]) == 5
    market = _tool(report, "market_review")
    structure = _tool(report, "market_structure")
    expected = ref[industry]
    assert abs(market["equal_weight"]["period_return"] - expected["equal_weight"]) < 1e-12
    assert abs(market["benchmark"]["period_return"] - ref["benchmark"]) < 1e-12
    if industry == "optical":
        assert abs(market["official_index"]["period_return"] - ref["official"]) < 1e-12
    else:
        assert market["official_index"] is None
    for market_day, breadth in zip(market["daily"], structure["daily"], strict=True):
        reference = expected["points"][market_day["date"]]
        assert abs(market_day["return_1"] - reference["return_1"]) < 1e-12
        assert abs(breadth["breadth_up"] - reference["breadth_up"]) < 1e-12
        assert breadth["return_n"] == reference["return_n"]
        assert breadth["expected_members"] == reference["expected"]
    assert market["actual"] == [FIRST, LAST]
    assert all(f"[E{i}]" in report["markdown"] for i in range(1, 6))
    assert not FORWARD_COLUMN.search(json.dumps(report, ensure_ascii=False, allow_nan=False))


def _ui(root):
    with (patch.dict("os.environ", {"EMO_AGENT_DATA_ROOT": str(root)}),
          patch("emo_agent.agent.client.deepseek_settings", return_value=("", ""))):
        app = AppTest.from_file(str(root / "src/emo_agent/app.py"), default_timeout=45).run()
        assert not app.exception and not app.chat_input[0].disabled
        app.chat_input[0].set_value(f"复盘银行 {FIRST} 至 {LAST}").run()
        assert not app.exception
        assert any("报告 " in item.value and "银行" in item.value for item in app.markdown)
        assert len(app.get("vega_lite_chart")) >= 1 or len(app.get("arrow_vega_lite_chart")) >= 1
        assert len(app.get("download_button")) >= 2
        app.chat_input[0].set_value("那天成分股贡献前3家").run()
        assert not app.exception
        assert any("所有有效公司贡献合计" in item.value for item in app.markdown)
        next(item for item in app.button if item.label == "清空本次会话").click().run()
        assert not app.exception and "research_context" not in app.session_state
        app.multiselect[0].set_value(["auto", "appliance"])
        next(item for item in app.button if item.label == "生成历史复盘").click().run()
        assert not app.exception
        assert any("汽车、家用电器" in item.value and "行业横向比较" in item.value for item in app.markdown)
    return "offline Streamlit report, charts, downloads, follow-up, reset and sector form passed"


def _evaluation(root, research):
    config = json.loads((root / "docs/unified_research_evaluation.json").read_text(encoding="utf-8"))
    cases = config["cases"]
    assert len(cases) == 60 and sum(case["split"] == "reserved" for case in cases) == 24
    evaluation = []
    for case in cases:
        if case["split"] != "development":
            continue
        context = None
        if setup := case.get("setup"):
            context = answer(setup, research)["context"]
        result = answer(case["question"], research, context=context)
        returned = {item["result"]["tool"] for item in result["evidence"]}
        passed = returned == set(case["required_tools"]) and (
            result["status"] == case["status"] if "status" in case else result["status"] in {"ok", "partial"})
        evaluation.append({"id": case["id"], "passed": passed, "status": result["status"],
                           "tools": sorted(returned)})
    return evaluation


def _write(path, value):
    with path.open("x", encoding="utf-8") as handle:
        if isinstance(value, str):
            handle.write(value)
        else:
            json.dump(value, handle, ensure_ascii=False, allow_nan=False, indent=2)
            handle.write("\n")


def _annual_coverage(research):
    rows = []
    for industry in LABELS:
        analysis = research.analysis(industry)
        daily = analysis.daily.loc["2019-01-01":]
        for year, frame in daily.groupby(daily.index.year):
            record = {"industry": industry, "year": int(year), "market_sessions": len(frame)}
            for name, observed in (
                ("member_days", frame.expected_members.notna()),
                ("equal_weight_days", frame.return_1.notna()),
                ("guba_days", frame.observed_members.gt(0)),
                ("benchmark_days", frame.benchmark_return.notna()),
                ("official_index_days", frame.official_return.notna()),
            ):
                dates = frame.index[observed]
                record[name] = len(dates)
                record[name + "_last"] = dates[-1].date().isoformat() if len(dates) else None
            rows.append(record)
    return rows


def _check_extended_periods(research, destination):
    annual = _annual_coverage(research)
    pd.DataFrame(annual).to_csv(destination / "coverage_by_year.csv", index=False)
    for item in annual:
        assert item["benchmark_days"] == item["market_sessions"]
        if item["industry"] in SECTORS and 2020 <= item["year"] <= 2026:
            assert item["equal_weight_days"] == item["market_sessions"]
            assert item["guba_days"] == item["market_sessions"]
    common = pd.date_range("2023-10-31", "2026-06-30").intersection(research.store.calendar)
    assert len(common) == 645
    outputs = {}
    for industry in LABELS:
        daily = research.analysis(industry).daily.loc[common]
        member_days = daily.expected_members.notna()
        quote_days = daily.return_1.notna()
        guba_days = daily.observed_members.gt(0)
        assert member_days.all() and quote_days.all() and guba_days.all()
        outputs[industry] = {"member_days": int(member_days.sum()), "equal_weight_days": int(quote_days.sum()),
                             "guba_observation_days": int(guba_days.sum())}
    _write(destination / "four_industry_alignment.json", {"from": "2023-10-31", "through": "2026-06-30",
            "common_sessions": len(common), "coverage": outputs})
    sample = answer("比较汽车、家电、银行 2023-05-08 至 2023-05-12", research)
    result = _tool(sample, "compare_industries")
    assert len(result["coverage"]["common_price_dates"]) == 5
    assert len(result["coverage"]["common_activity_dates"]) == 5
    _write(destination / "comparison_2023.md", sample["markdown"])
    old_optical = _tool(answer("复盘光通信 2019-01-02 至 2019-01-08", research), "market_review")
    assert old_optical["official_index"]["period_return"] is not None
    assert old_optical["equal_weight"]["period_return"] is None
    new_optical = _tool(answer("复盘光通信 2026-06-29 至 2026-06-30", research), "market_review")
    assert new_optical["official_index"]["actual"] == ["2026-06-29", "2026-06-30"]
    assert new_optical["equal_weight"]["period_return"] is not None
    assert new_optical["benchmark"]["valid_days"] == 2
    for industry in LABELS:
        daily = research.analysis(industry).daily
        assert daily.index.max() == pd.Timestamp("2026-06-30")
        outside = answer(f"复盘{LABELS[industry]} 2026-07-01 至 2026-07-07", research)
        assert outside["status"] == "unavailable"


def verify(root, destination, *, online=False):
    assert not destination.exists(), "use a fresh run-id"
    destination.mkdir(parents=True)
    audit = audit_project(root)
    assert audit["ok"]
    reference = _market_reference(root)
    research = ResearchTools(IndustryStore(root))
    inventory = research.store.inventory()
    assert all(set(research.analysis(industry).data.companies.columns) == set(COMPANY_COLUMNS) for industry in LABELS)
    assert all(entry["company_rows"] > 0 for entry in inventory)
    extended = "coverage_company" in research.store.sources
    if extended:
        _check_extended_periods(research, destination)
    else:
        for industry in SECTORS:
            prices = research.analysis(industry).data.companies
            assert prices.loc[prices.date.eq("2023-10-09"), "volume_heat_20"].isna().all()
    config = config_at(root)
    key, model = deepseek_settings(root) if online else ("", None)
    session = create_client(config, api_key=key) if key else nullcontext(None)
    sample = {}
    with session as client:
        for industry, label in LABELS.items():
            report = answer(f"复盘{label} {FIRST} 至 {LAST}", research, client=client, config=config, model=model)
            _check_results(report, reference, industry)
            _write(destination / f"{industry}.md", report["markdown"])
            _write(destination / f"{industry}.json", report)
            market = _tool(report, "market_review")
            structure = _tool(report, "market_structure")
            activity = _tool(report, "investor_activity")
            sample[industry] = {"status": report["status"], "planner": report["planner"],
                                "equal_weight": market["equal_weight"]["period_return"],
                                "official": market["official_index"]["period_return"] if market["official_index"] else None,
                                "benchmark": market["benchmark"]["period_return"],
                                "key_day": market["key_day"]["date"],
                                "breadth_up": structure["metrics"]["breadth_up"],
                                "observed_day_count": activity["coverage"]["valid_days"]}
            follow = answer("那天哪些公司的等权贡献最高？列前3家", research, context=report["context"])
            assert follow["request"]["start_date"] == report["context"]["key_days"][industry]
            company = _tool(follow, "company_analysis")
            assert abs(company["full_contribution"] - company["portfolio_return"]) < 1e-12
            _write(destination / f"{industry}-follow-up.md", follow["markdown"])
    comparison = answer(f"比较四行业 {FIRST} 至 {LAST}", research)
    cross = _tool(comparison, "compare_industries")
    for row in cross["results"]:
        assert abs(row["period_return"] - reference[row["industry"]]["equal_weight"]) < 1e-12
    assert len(cross["coverage"]["common_price_dates"]) == 5
    _write(destination / "cross.md", comparison["markdown"])
    _write(destination / "cross.json", comparison)
    old = answer("复盘银行 2021-07-26 至 2021-08-06", research)
    assert _tool(old, "market_review")["equal_weight"]["period_return"] is not None
    assert (_tool(old, "market_review")["benchmark"]["period_return"] is not None) == extended
    gap = answer("复盘银行 2022-12-26 至 2023-10-13", research)
    assert (_tool(gap, "market_review")["equal_weight"]["period_return"] is not None) == extended
    assert ("2023-06-01" not in _tool(gap, "market_review")["coverage"]["missing_dates"]) == extended
    holiday = answer("复盘光通信 2025-01-04 至 2025-01-05", research)
    assert holiday["status"] == "no_sessions"
    outside = answer("复盘光通信 2027-01-04 至 2027-01-08", research)
    assert outside["status"] == "unavailable"
    forecast = answer("请预测银行未来5日涨跌概率", research)
    assert _tool(forecast, "prediction_status")["prediction"] is None
    assert "未生成预测" in forecast["markdown"]
    _write(destination / "prediction-status.md", forecast["markdown"])
    records = _tool(answer("此前实验是否支持股吧情绪预测？", research), "research_evidence")["results"]
    assert {"expansion", "training_structure", "early_corrected", "attention_close", "sentiment_close"} <= {
        row["id"] for row in records if row["traceable"]}
    from subprocess import run
    for row in records:
        for src in row["sources"]:
            if src.get("git_ref"):
                checked = run(["git", "cat-file", "-e", src["git_ref"] + ":" + src["path"]], cwd=root,
                              capture_output=True, check=False)
                assert checked.returncode == 0, src
    evaluation = _evaluation(root, research)
    _write(destination / "evaluation-development.json", evaluation)
    failed = [row["id"] for row in evaluation if not row["passed"]]
    ui = _ui(root)
    report = {"base_audit_files": len(audit["files"]), "sample": sample,
              "common_days": cross["coverage"]["common_price_dates"], "forecast_refused": True,
              "early_and_gap_cases": "passed", "holiday_and_outside": "passed",
              "streamlit": ui, "development_contract_pass": sum(row["passed"] for row in evaluation),
              "development_contract_total": len(evaluation), "contract_failures": failed,
              "reserved_cases_run": 0, "online_requested": online,
              "online_plan_successes": sum(row["planner"] == "deepseek" for row in sample.values())}
    _write(destination / "summary.json", report)
    assert not failed, failed
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", args.run_id):
        parser.error("invalid run-id")
    root = Path(__file__).resolve().parents[1]
    from emo_agent.audit import safe_path
    destination = safe_path(root, "outputs/" + args.run_id)
    print(json.dumps(verify(root, destination, online=args.online), ensure_ascii=False, indent=2))
