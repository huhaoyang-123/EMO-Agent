"""Allowlisted analysis endpoints for the historical research workflow."""
import numpy as np
import pandas as pd

from emo_agent.agent.registry import _parse
from emo_agent.agent.schemas import DATES, bounded, choice, tool
from emo_agent.analysis.loader import number
from .data import ACTIVITY
from .metrics import (
    ACTIVITY_FIELDS, MIN_COVERAGE, MIN_MEMBERS, IndustryAnalysis, compound, iso, rows, span, validate_window,
)

COMPANY_METRICS = (
    "period_return", "volatility", "contribution", "volume_shares", "volume_heat_20",
    "amount_cny", "float_value_cny", *ACTIVITY,
)
ANOMALY_METRICS = ("return_1", "relative_return", "official_return", "official_relative_return",
                   "breadth_up", "return_dispersion", *ACTIVITY)
IDS = ("optical", "auto", "appliance", "bank")
REQUEST = {**DATES, "industry": choice(IDS)}
SCHEMAS = {definition["function"]["name"]: definition["function"]["parameters"]
           for definition in (
    tool("market_review", "历史行业行情、同日宽基及关键交易日", REQUEST),
    tool("market_structure", "历史成员涨跌比例及横截面离散", REQUEST),
    tool("company_analysis", "区间公司指标排序或单一证券明细",
         {**REQUEST, "metric": choice(COMPANY_METRICS, default="period_return"),
          "direction": choice(("highest", "lowest"), default="highest"), "top_n": bounded("integer", 1, 20, 5),
          "code": {"type": "string", "pattern": r"(?:|(?:(?:SH|SZ|BJ)\.)?[0-9]{6})", "default": ""}}),
    tool("investor_activity", "发帖关注、方向及其与行情的同期关系", REQUEST),
    tool("find_anomalies", "筛选历史统计异常候选",
         {**REQUEST, "metric": choice(ANOMALY_METRICS, default="return_1"),
          "lookback": bounded("integer", 15, 252, 20),
          "threshold": bounded("number", 0.5, 10, 2.5)}),
    tool("compare_industries", "同口径共同日期比较",
         {**DATES, "industries": {"type": "array", "items": choice(IDS), "minItems": 2,
                                  "maxItems": 4, "uniqueItems": True}}),
    tool("research_evidence", "查阅登记的已完成历史研究",
         {"topic": choice(("all", "prediction", "attention", "direction", "structure", "limitations"),
                          default="all")}),
    tool("prediction_status", "明确查询某行业期限是否有已批准模型",
         {"industry": choice(IDS), "horizon": choice((1, 5, 20), "integer", default=5)}),
)}


class ResearchTools:
    def __init__(self, store):
        self.store = store
        self.analyses = {}

    def analysis(self, industry):
        if industry not in self.analyses:
            self.analyses[industry] = IndustryAnalysis(self.store.get(industry))
        return self.analyses[industry]

    def execute(self, name, raw):
        args = _parse(name, raw, schemas=SCHEMAS)
        if name == "compare_industries":
            return self.cross(**args)
        if name == "research_evidence":
            from .evidence import research_evidence
            return research_evidence(self.store.root, **args)
        industry = args.pop("industry")
        if name == "prediction_status":
            from .evidence import prediction_status
            return prediction_status(self.store.root, industry, **args)
        analysis = self.analysis(industry)
        indexed = {"market_review": analysis.market, "market_structure": analysis.structure}
        if name in indexed:
            return indexed[name](**args)
        return {"company_analysis": company, "investor_activity": activity,
                "find_anomalies": anomalies}[name](analysis, **args)

    def cross(self, industries, start_date, end_date):
        validate_window(start_date, end_date)
        analyses = [self.analysis(industry) for industry in industries]
        sliced = [a.selected(start_date, end_date) for a in analyses]
        dates = sliced[0].index
        for part in sliced[1:]:
            dates = dates.union(part.index)
        parts = [frame.reindex(dates) for frame in sliced]
        valid = pd.concat([frame.return_1.notna() for frame in parts], axis=1).all(axis=1)
        common = dates[valid]
        behavior = pd.concat([frame.activity_coverage.ge(MIN_COVERAGE) &
                              frame.observed_members.ge(MIN_MEMBERS) for frame in parts], axis=1).all(axis=1)
        behavior_days = dates[behavior]
        benchmarks = pd.concat([frame.benchmark_return.loc[common] for frame in parts], axis=1)
        shared_benchmark = benchmarks.notna().all(axis=1) & benchmarks.nunique(axis=1).eq(1)
        benchmark = compound(benchmarks.iloc[:, 0]) if len(common) >= 2 and shared_benchmark.all() else None
        warnings = []
        if len(common) < 2:
            warnings.append("共同有效行情少于两个交易日，暂停排名。")
        elif len(common) < len(dates):
            warnings.append("收益只复合列出的共同有效交易日，日期之间可能存在缺口。")
        if benchmark is None and len(common) >= 2:
            warnings.append("共同日期未取得完整宽基收益，宽基差值为空。")
        if not len(behavior_days):
            warnings.append("没有同时达到股吧观测覆盖门槛的共同日期。")
        metrics = {}
        for key in ACTIVITY:
            mask = pd.concat([frame[key + "_n"].div(frame.expected_members).ge(MIN_COVERAGE)
                              & frame[key + "_n"].ge(MIN_MEMBERS) for frame in parts], axis=1).all(axis=1)
            metrics[key] = dates[behavior & mask]
        comparisons = []
        exclusions = []
        sources = {}
        for name, frame, analysis in zip(industries, parts, analyses, strict=True):
            stats = analysis.envelope("compare_industries", start_date, end_date,
                                      analysis.selected(start_date, end_date), "return_1", set(analysis.data.sources))
            warnings.extend(stats["warnings"])
            sources.update(stats["sources"])
            chosen = frame.loc[common]
            observed = frame.loc[behavior_days]
            total = compound(chosen.return_1) if len(common) >= 2 else None
            comparisons.append({
                "industry": name, "period_return": total, "volatility": number(chosen.return_1.std(ddof=1)),
                "relative_return": None if total is None or benchmark is None else total - benchmark,
                "breadth_up": number(chosen.breadth_up.mean()), "dispersion": number(chosen.return_dispersion.mean()),
                "price_days": int(frame.return_1.notna().sum()), "activity_days": int(frame.activity_coverage.ge(MIN_COVERAGE).sum()),
                "common_price_coverage": number(chosen.return_coverage.mean()),
                "common_activity_coverage": number(observed.activity_coverage.mean()),
                "common_activity_slot_coverage": number(observed.slot_coverage.mean()),
                **{key: number(frame.loc[metric_days, key].mean()) for key, metric_days in metrics.items()},
            })
            exclusions.append({"industry": name, "missing_price_dates": [iso(d) for d in dates[frame.return_1.isna()]],
                               "insufficient_activity_dates": [iso(d) for d in dates[
                                   ~frame.activity_coverage.ge(MIN_COVERAGE) | ~frame.observed_members.ge(MIN_MEMBERS)]]})
        ranking = sorted(comparisons, key=lambda x: (-x["period_return"], x["industry"])) if len(common) >= 2 else []
        rankings = {}
        if ranking:
            for metric, descending in (("period_return", True), ("volatility", False),
                                       ("breadth_up", True), ("dispersion", False)):
                values = [x for x in comparisons if x[metric] is not None]
                values.sort(key=lambda x: ((-1 if descending else 1) * x[metric], x["industry"]))
                rankings[metric] = [x["industry"] for x in values]
        if len(common) < 2:
            status = "unavailable"
        else:
            status = "partial" if len(common) < len(dates) or any(
                start_date < iso(a.data.calendar.min()) or end_date > iso(a.data.calendar.max()) for a in analyses
            ) or len(behavior_days) < len(dates) or any(len(days) < len(dates) for days in metrics.values()) else "ok"
        return {"tool": "compare_industries", "status": status, "industries": industries,
                "requested": [start_date, end_date], "actual": span(common),
                "coverage": {"calendar_days": len(dates), "valid_days": len(common),
                             "common_price_fraction": len(common) / len(dates) if len(dates) else None,
                             "common_price_dates": [iso(d) for d in common], "common_activity_dates": [iso(d) for d in behavior_days],
                             "behavior_metric_dates": {key: [iso(d) for d in days] for key, days in metrics.items()},
                             "excluded": exclusions},
                "method": "沪深 A 股历史在池成员日收益等权；共同交易日复合；金额、规模不跨源排名。",
                "ranking": [x["industry"] for x in ranking], "rankings": rankings, "results": comparisons,
                "benchmark": benchmark, "warnings": list(dict.fromkeys(warnings)), "sources": sources}


def company(analysis, start_date, end_date, metric="period_return", direction="highest", top_n=5, code=""):
    frame = analysis.selected(start_date, end_date)
    data = analysis.data
    candidates = data.companies.loc[data.companies.date.isin(frame.index)].copy()
    source_names = {"calendar", "early_calendar", "members", "opt_prices", "panel", "price_inventory"}
    if metric in ACTIVITY or code:
        source_names.update({"opt_activity", "opt_trace", "early_trace", "recent_trace"})
    if not code:
        candidates = candidates.loc[~candidates.exchange.eq("BJ")]
    else:
        exchange, _, key = code.rpartition(".")
        candidates = candidates.loc[candidates.code.eq(key)]
        if exchange:
            candidates = candidates.loc[candidates.exchange.eq(exchange)]
    if metric == "contribution":
        denominator = frame.return_n
        previous = (1 + frame.return_1).cumprod().shift(fill_value=1)
        candidates["contribution"] = candidates.return_1 / candidates.date.map(denominator / previous)
    col = "return_1" if metric in ("period_return", "volatility") else metric
    counts = candidates.groupby("date")[col].count().reindex(frame.index).fillna(0)
    availability = frame.assign(candidate_values=counts.where(counts.gt(0)))
    envelope = analysis.envelope("company_analysis", start_date, end_date, availability,
                                 "candidate_values", source_names)
    warnings = envelope["warnings"]
    results = []
    for (exchange, key), group in candidates.groupby(["exchange", "code"]):
        values = group[col].dropna()
        coverage = len(values) / len(group)
        value = None
        if not envelope["coverage"]["calendar_truncated"] and len(values):
            if metric in ("period_return", "volatility"):
                if len(values) == len(frame):
                    value = compound(values) if metric == "period_return" else number(values.std(ddof=1))
            elif metric == "contribution":
                if not frame.return_1.isna().any() and exchange != "BJ":
                    value = number(values.sum())
            elif coverage >= MIN_COVERAGE:
                value = number(values.mean())
        if value is not None or code:
            results.append({"code": key, "exchange": exchange, "symbol": f"{exchange}.{key}",
                            "member_days": len(group), "valid_days": len(values), "coverage": coverage,
                            "value": value, "actual": span(pd.DatetimeIndex(group.loc[values.index, "date"]))})
    if metric == "contribution" and code and candidates.exchange.eq("BJ").any():
        warnings.append("北交所证券可查询公司指标，沪深等权序列未纳入该证券。")
    if not results or all(row["value"] is None for row in results):
        warnings.append("未达到所选公司指标的覆盖要求，区间指标或排名为空。")
        if envelope["status"] != "no_sessions":
            envelope["status"] = "unavailable"
    results.sort(key=lambda row: ((-1 if direction == "highest" else 1) * (row["value"] or 0), row["code"]))
    trace_columns = ["code", "exchange", "market_state", "return_1", "adj_close", "volume_shares",
                     "volume_heat_20", "amount_cny", "float_value_cny", "observed_slots", "expected_slots", *ACTIVITY]
    if metric == "contribution":
        trace_columns.append("contribution")
    envelope.update(metric=metric, results=results[:top_n], eligible_companies=len(results),
                    portfolio_return=compound(frame.return_1) if metric == "contribution" and
                    not envelope["coverage"]["calendar_truncated"] else None,
                    full_contribution=number(sum(x["value"] for x in results if x["value"] is not None))
                    if metric == "contribution" and not code and results else None,
                    company_daily=rows(candidates.set_index("date")[trace_columns]) if code else [])
    return envelope


def activity(analysis, start_date, end_date):
    frame = analysis.selected(start_date, end_date)
    primary = "official_return" if analysis.data.spec.official_index else "return_1"
    joined = frame.dropna(subset=[primary, "net_sentiment", "activity_coverage"]).copy()
    joined = joined[joined.activity_coverage.ge(MIN_COVERAGE) &
                    joined.net_sentiment_n.div(joined.expected_members).ge(MIN_COVERAGE) &
                    joined.net_sentiment_n.ge(MIN_MEMBERS)]
    opposite = joined[joined[primary].mul(joined.net_sentiment).lt(0)]
    corr = (joined[primary].corr(joined.net_sentiment) if len(joined) >= 3 and joined[primary].nunique() > 1
            and joined.net_sentiment.nunique() > 1 else None)
    present = frame.assign(activity_present=frame.observed_members.where(frame.observed_members.gt(0)))
    envelope = analysis.envelope("investor_activity", start_date, end_date, present, "activity_present",
                                 set(analysis.data.sources))
    envelope["warnings"].append("股吧按统计窗口结束时间归属，CNRDS 首次真实可得时间及修订未核实。")
    if frame.activity_coverage.lt(MIN_COVERAGE).any():
        envelope["warnings"].append("部分日期股吧公司覆盖低于 80%，日均值只描述有观测的样本。")
        if envelope["status"] == "ok":
            envelope["status"] = "partial"
    envelope.update(metrics={key: number(frame[key].mean()) for key in ACTIVITY_FIELDS},
                    relation={"market_basis": primary, "n": len(joined), "actual": span(joined.index),
                              "pearson": number(corr), "divergence_days": len(opposite),
                              "examples": rows(opposite[[primary, "net_sentiment", "activity_coverage"]].head(20))},
                    daily=rows(frame[list(ACTIVITY_FIELDS)]))
    return envelope


def anomalies(analysis, start_date, end_date, metric="return_1", lookback=20, threshold=2.5):
    frame = analysis.selected(start_date, end_date)
    daily = analysis.daily
    series = daily[metric]
    if metric in ACTIVITY:
        series = series.where(daily[metric + "_n"].div(daily.expected_members).ge(MIN_COVERAGE) &
                              daily[metric + "_n"].ge(MIN_MEMBERS))
    baseline = series.shift().rolling(lookback, min_periods=lookback)
    sd = baseline.std(ddof=1)
    score = ((series - baseline.mean()) / sd.where(sd.gt(0))).where(lambda s: np.isfinite(s))
    days = frame.assign(value=series.reindex(frame.index), z=score.reindex(frame.index))
    candidates = days[days.z.abs().ge(threshold)].assign(magnitude=lambda f: f.z.abs())
    candidates = candidates.sort_values("magnitude", ascending=False, kind="stable")
    envelope = analysis.envelope("find_anomalies", start_date, end_date, days, "z", set(analysis.data.sources))
    envelope.update(metric=metric, lookback=lookback, threshold=threshold, count=len(candidates),
                    results=rows(candidates[["value", "z", "return_coverage", "activity_coverage"]].head(20)))
    return envelope
