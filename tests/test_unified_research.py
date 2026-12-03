import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from emo_agent.dataset import sha256
from emo_agent.research.data import ACTIVITY, COMPANY_COLUMNS, IndustryData, IndustryStore, PANEL_COLUMNS
from emo_agent.research.metrics import IndustryAnalysis
from emo_agent.research.tools import ResearchTools, company
from emo_agent.research.workflow import answer, parse_question

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ("target_1", "target_5", "return_forward_1", "return_forward_5", "label_end_date_1",
             "label_end_date_5", "eligible_1", "eligible_5", "reason_1", "reason_5")


class FixtureStore:
    root = ROOT
    calendar = pd.bdate_range("2025-01-02", periods=35)
    industries = IndustryStore(ROOT).industries

    def get(self, industry):
        dates = self.calendar
        rows = []
        for offset, day in enumerate(dates):
            for key, ret in (("000001", (-1)**offset * .02), ("600001", .01), ("920808", .9)):
                exchange = {"000001": "SZ", "600001": "SH", "920808": "BJ"}[key]
                if exchange == "BJ" and industry != "optical":
                    continue
                if industry == "bank" and offset == 34 and key == "600001":
                    continue
                if (industry == "auto" and offset == 30) or (industry == "bank" and offset == 31):
                    ret = float("nan")
                row = dict.fromkeys(COMPANY_COLUMNS, float("nan"))
                row.update(date=day, code=key, exchange=exchange, market_state="traded", return_1=ret,
                           posts=4, pos=2, neg=1, neutral=1, observed_hours=24, expected_hours=24,
                           observed_slots=2, expected_slots=2, **dict.fromkeys(ACTIVITY, .25))
                rows.append(row)
        index = pd.DataFrame({"return_1": .001, "close": 100, "source": "csindex_official"}, index=dates)
        official = index.assign(return_1=.03) if industry == "optical" else index.iloc[:0].reindex(dates)
        if industry == "appliance":
            index.loc[dates[32], "return_1"] = None
        return IndustryData(self.industries[industry], dates, pd.DataFrame(rows), official, index, {}, [])


@pytest.fixture
def engine():
    return ResearchTools(FixtureStore())


def window(engine, left, right):
    dates = engine.store.calendar
    return [dates[left].date().isoformat(), dates[right].date().isoformat()]


def run(engine, name, left, right, **parameters):
    a, b = window(engine, left, right)
    value = engine.execute(name, json.dumps(dict(start_date=a, end_date=b, **parameters)))
    json.dumps(value, allow_nan=False)
    return value


def test_market_official_and_equal_weight_are_distinct_and_breadth_reconciles(engine):
    market = run(engine, "market_review", 25, 27, industry="optical")
    structure = run(engine, "market_structure", 25, 27, industry="optical")
    assert market["official_index"]["period_return"] == pytest.approx(1.03**3 - 1)
    assert market["equal_weight"]["period_return"] == pytest.approx(.995 * 1.015 * .995 - 1)
    assert market["relative"]["official_index"] == pytest.approx(1.03**3 - 1.001**3)
    for row in structure["daily"]:
        assert row["excluded_bj_members"] == 1
        assert row["expected_members"] == 2
        assert sum(row[x] for x in ("breadth_up", "breadth_flat", "breadth_down")) == pytest.approx(1)
    assert market["key_day"]["date"] == window(engine, 25, 25)[0]


def test_contributions_link_exactly_and_bj_is_excluded_only_from_equal_weight(engine):
    a, b = window(engine, 25, 27)
    analysis = engine.analysis("optical")
    result = company(analysis, a, b, "contribution")
    assert result["portfolio_return"] == pytest.approx(result["full_contribution"], abs=1e-15)
    assert len(result["results"]) == 2
    single = company(analysis, a, b, "period_return", code="BJ.920808")
    assert single["results"][0]["value"] == pytest.approx(1.9**3 - 1)
    assert all(row["exchange"] == "BJ" for row in single["company_daily"])
    assert FORBIDDEN[0] not in json.dumps(single)


def test_missing_days_stop_compounding_and_comparison_uses_identical_days(engine):
    market = run(engine, "market_review", 29, 33, industry="auto")
    assert market["status"] == "partial"
    assert market["equal_weight"]["period_return"] is None
    cross = run(engine, "compare_industries", 29, 33, industries=["optical", "auto", "appliance", "bank"])
    dates = [window(engine, i, i)[0] for i in (29, 32, 33)]
    assert cross["coverage"]["common_price_dates"] == dates
    assert cross["coverage"]["common_activity_dates"] == [window(engine, i, i)[0] for i in range(29, 34)]
    assert cross["benchmark"] is None
    assert all(row["period_return"] == pytest.approx(.995 * 1.015 * .995 - 1) for row in cross["results"])
    one_day = run(engine, "compare_industries", 29, 29, industries=["optical", "auto"])
    assert one_day["ranking"] == [] and one_day["rankings"] == {}


def test_anomaly_requires_immediately_preceding_window_and_no_future_columns(engine):
    auto = run(engine, "find_anomalies", 29, 34, industry="auto", lookback=15)
    assert auto["coverage"]["valid_days"] == 1
    assert all(field not in PANEL_COLUMNS and field not in COMPANY_COLUMNS for field in FORBIDDEN)
    a, b = window(engine, 25, 25)
    with pytest.raises(ValueError):
        engine.execute("company_analysis", json.dumps({"industry": "optical", "start_date": a, "end_date": b,
                                                       "metric": "target_5"}))
    with pytest.raises(ValueError):
        engine.execute("market_review", '{"industry":"bank","industry":"auto","start_date":"2025-01-01","end_date":"2025-01-03"}')
    with pytest.raises(ValueError):
        engine.execute("compare_industries", json.dumps({"industries": ["auto", "auto"],
                                                       "start_date": a, "end_date": b}))


def test_missing_data_and_holiday_are_distinct(engine, tmp_path):
    (tmp_path / "configs").mkdir()
    config = (ROOT / "configs/industries_v1.json").read_text(encoding="utf-8")
    (tmp_path / "configs/industries_v1.json").write_text(config, encoding="utf-8")
    missing = IndustryAnalysis(IndustryStore(tmp_path).get("optical"))
    unavailable = missing.market("2025-01-04", "2025-01-04")
    assert unavailable["status"] == "unavailable"
    assert unavailable["benchmark"]["period_return"] is None
    a = engine.analysis("optical")
    assert a.market("2025-01-04", "2025-01-05")["status"] == "no_sessions"
    assert a.market("2026-01-04", "2026-01-05")["status"] == "unavailable"


def test_backfilled_sources_keep_cutoff_when_using_frozen_fallback(tmp_path):
    cfg = tmp_path / "configs"
    cfg.mkdir()
    dates = "date\n2026-06-30\n2026-07-01\n"
    for name in ("calendar.csv", "early.csv"):
        (tmp_path / name).write_text(dates, encoding="utf-8")
    quote = tmp_path / "optical.csv"
    quote.write_text("date,close,source,amount_100m\n2026-06-30,100,csindex_official,1\n"
                     "2026-07-01,110,csindex_official,1\n", encoding="utf-8")
    prior = {"path": quote.name, "sha256": sha256(quote)}
    sources = {
        "calendar": {"path": "calendar.csv", "sha256": sha256(tmp_path / "calendar.csv")},
        "early_calendar": {"path": "early.csv", "sha256": sha256(tmp_path / "early.csv")},
        "official": {"path": "not_downloaded.csv", "sha256": "unused", "fallback": prior},
    }
    config = {"schema_version": 1, "analysis_through": "2026-06-30", "sources": sources, "industries": []}
    (cfg / "industries_v1.json").write_text(json.dumps(config), encoding="utf-8")
    store = IndustryStore(tmp_path)
    assert store.calendar.tolist() == [pd.Timestamp("2026-06-30")]
    assert store.official.date.tolist() == [pd.Timestamp("2026-06-30")]
    assert store.reference("official", "date")["fallback_used"]


def test_request_scope_follow_up_and_no_prediction(engine):
    a, b = window(engine, 25, 27)
    first = answer(f"复盘光通信 {a} 至 {b}", engine)
    follow = answer("那天有哪些公司的等权贡献最高，列前2家", engine, context=first["context"])
    row = follow["evidence"][0]["result"]
    assert follow["request"]["start_date"] == first["context"]["key_days"]["optical"]
    assert row["tool"] == "company_analysis" and row["metric"] == "contribution" and len(row["results"]) == 2
    assert answer("银行那天的异常", engine, context=first["context"])["status"] == "needs_input"
    assert parse_question("光通信 2025 年一季度", engine.store).end_date == "2025-03-31"
    assert answer("银行 2025 年 7 月到 9 月的走势", engine)["status"] == "needs_input"
    assert answer("请展示 return_forward_5", engine)["status"] == "unsupported"
    pred = answer("请预测银行未来5日涨跌概率", engine)
    assert pred["evidence"][0]["result"]["prediction"] is None
    assert "未生成预测" in pred["markdown"]


def test_llm_cannot_extend_scope_or_write_report(engine):
    a, b = window(engine, 25, 27)
    q = f"复盘银行 {a} 至 {b}"
    received = []

    def planned(arguments):
        def complete(**kw):
            received.append(kw)
            function = SimpleNamespace(name="plan_research", arguments=arguments)
            call = SimpleNamespace(type="function", id="plan", function=function)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[call]))])
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))

    valid = answer(q, engine, client=planned('{"focus":"market_structure"}'), config={"model": "mock"})
    assert valid["planner"] == "deepseek"
    assert valid["evidence"][0]["result"]["tool"] == "market_structure"
    assert received[0]["messages"][-1]["content"] == q and len(received[0]["messages"]) == 2
    invalid = answer(q, engine, client=planned('{"focus":"market_review","industry":"auto"}'),
                     config={"model": "mock"})
    assert invalid["planner"] == "local_fallback"
    assert all(e["parameters"]["industry"] == "bank" for e in invalid["evidence"])
    assert {e["result"]["tool"] for e in invalid["evidence"]} == {e["result"]["tool"] for e in valid["evidence"]}
