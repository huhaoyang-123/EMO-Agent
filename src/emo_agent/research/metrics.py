"""Deterministic market and member metrics used by all four industries."""
from functools import cached_property

import numpy as np
import pandas as pd

from emo_agent.analysis.loader import date_pair, number, records
from .data import ACTIVITY

MIN_COVERAGE = 0.8
MIN_MEMBERS = 2
MARKET_FIELDS = ("return_1", "official_return", "benchmark_return", "relative_return",
                 "official_relative_return", "volume_shares", "amount_cny", "official_amount_100m")
STRUCTURE_FIELDS = ("breadth_up", "breadth_flat", "breadth_down", "return_dispersion",
                    "expected_members", "return_n", "return_coverage", "excluded_bj_members")
ACTIVITY_FIELDS = ("observed_members", "activity_coverage", "slot_coverage", "hour_coverage",
                   "posts", *ACTIVITY, *(key + "_n" for key in ACTIVITY))


def validate_window(start, end):
    dates = date_pair(start, end)
    if (dates[1] - dates[0]).days >= 366:
        raise ValueError("单次分析最多覆盖 366 个自然日。")
    return dates


def iso(date):
    return date.date().isoformat()


def span(dates):
    return [iso(dates.min()), iso(dates.max())] if len(dates) else None


def rows(frame):
    if frame.empty:
        return []
    return records(frame.rename_axis("date").reset_index().assign(date=lambda f: f.date.dt.strftime("%Y-%m-%d")))


def compound(returns):
    if returns.empty or returns.isna().any():
        return None
    return number((1 + returns).prod() - 1)


def metric_summary(returns, requested_complete):
    valid = returns.dropna()
    complete = bool(requested_complete and len(valid) and len(valid) == len(returns))
    return {"period_return": compound(returns) if complete else None,
            "volatility": number(returns.std(ddof=1)) if complete else None,
            "valid_days": len(valid), "actual": span(valid.index),
            "missing_days": len(returns) - len(valid)}


class IndustryAnalysis:
    def __init__(self, data):
        self.data = data

    @cached_property
    def daily(self):
        data = self.data
        all_companies = data.companies
        frame = pd.DataFrame(index=data.calendar)
        frame["official_return"] = data.official.return_1.astype(float)
        frame["official_amount_100m"] = (data.official["amount_100m"].astype(float)
                                         if "amount_100m" in data.official else np.nan)
        frame["benchmark_return"] = data.benchmark.return_1.astype(float)
        frame["official_relative_return"] = frame.official_return - frame.benchmark_return
        members = all_companies.loc[~all_companies.exchange.eq("BJ")].copy()
        stock_return = members.return_1.astype(float)
        members["up"] = stock_return.gt(0).where(stock_return.notna())
        members["flat"] = stock_return.eq(0).where(stock_return.notna())
        members["down"] = stock_return.lt(0).where(stock_return.notna())
        members["observed"] = members.observed_hours.gt(0)
        groups = members.groupby("date", sort=False)
        aggregates = groups.agg(
            expected_members=("code", "size"), return_n=("return_1", "count"),
            return_1=("return_1", "mean"), return_dispersion=("return_1", "std"),
            breadth_up=("up", "mean"), breadth_flat=("flat", "mean"), breadth_down=("down", "mean"),
            observed_members=("observed", "sum"),
            **{key: (key, "mean") for key in ACTIVITY},
            **{key + "_n": (key, "count") for key in ACTIVITY},
        )
        frame = frame.join(aggregates)
        frame["excluded_bj_members"] = all_companies[all_companies.exchange.eq("BJ")].groupby("date").size()
        counts = ["return_n", "observed_members", "excluded_bj_members", *(key + "_n" for key in ACTIVITY)]
        frame[counts] = frame[counts].where(frame.expected_members.isna(), frame[counts].fillna(0))
        frame["return_coverage"] = frame.return_n / frame.expected_members
        frame["activity_coverage"] = frame.observed_members / frame.expected_members
        valid = frame.return_coverage.ge(MIN_COVERAGE) & frame.return_n.ge(MIN_MEMBERS)
        price_metrics = ["return_1", "return_dispersion", "breadth_up", "breadth_flat", "breadth_down"]
        frame[price_metrics] = frame[price_metrics].where(valid, np.nan, axis=0).astype(float)
        frame["relative_return"] = frame.return_1 - frame.benchmark_return
        observed_sums = groups[["posts", "observed_slots", "expected_slots", "observed_hours",
                                "expected_hours"]].sum(min_count=1)
        for label in ("slot", "hour"):
            expected = observed_sums["expected_" + label + "s"]
            frame[label + "_coverage"] = observed_sums["observed_" + label + "s"] / expected.where(expected.gt(0))
        frame["posts"] = observed_sums.posts
        totals = groups[["volume_shares", "amount_cny"]].sum(min_count=1)
        for key in totals:
            counted = groups[key].count().reindex(frame.index)
            frame[key] = totals[key].reindex(frame.index).where(counted.eq(frame.expected_members))
            frame[key + "_n"] = counted
        return frame.sort_index()

    def selected(self, start, end):
        first, last = validate_window(start, end)
        return self.daily.loc[first:last]

    def envelope(self, tool, start, end, frame, column, source_names):
        days = frame.index
        first, last = validate_window(start, end)
        calendar = self.data.calendar
        outside = (not len(calendar) or last < calendar.min() or first > calendar.max())
        truncated = (not outside and (first < calendar.min() or last > calendar.max()))
        valid = frame.index[frame[column].notna()]
        status = ("unavailable" if outside else "no_sessions" if not len(days) else
                  "unavailable" if not len(valid) else
                  "partial" if len(valid) != len(days) or truncated else "ok")
        warnings = list(self.data.warnings)
        if outside:
            warnings.append("请求位于可核验交易日历之外，交易及收益状态未知。")
        elif not len(days):
            warnings.append("所选区间位于交易日历快照内，没有交易日。")
        elif not len(valid):
            warnings.append("所选区间有交易日，但该指标没有可用观测。")
        elif len(valid) != len(days):
            warnings.append("区间内部分交易日无数据或未达到覆盖门槛。")
        if truncated:
            warnings.append("请求部分日期超出可核验日历，整段结果不可用。")
        fringe = self.data.official_calendar_dates
        if fringe is not None and len(days.intersection(fringe)):
            warnings.append("区间部分交易日以官方指数快照的交易记录为准。")
        sources = set(source_names)
        if sources & {"calendar", "official", "benchmark"}:
            sources.add("coverage_index")
        if "panel" in sources:
            sources.update({"coverage_company", "coverage_security_directory"})
        if sources & {"early_trace", "recent_trace"}:
            sources.add("coverage_guba_2023")
        return {"tool": tool, "status": status, "industry": self.data.spec.id, "requested": [start, end],
                "actual": span(valid), "coverage": {"calendar_days": len(days), "valid_days": len(valid),
                "missing_dates": [iso(day) for day in days.difference(valid)], "calendar_truncated": truncated},
                "warnings": warnings, "sources": {key: val for key, val in self.data.sources.items()
                                                   if key in sources}}

    def market(self, start_date, end_date):
        frame = self.selected(start_date, end_date)
        official = bool(self.data.spec.official_index)
        primary = "official_return" if official and frame.official_return.notna().any() else "return_1"
        envelope = self.envelope("market_review", start_date, end_date, frame, primary,
                                 {"calendar", "early_calendar", "official", "benchmark", "members", "opt_prices", "panel",
                                  "price_inventory"})
        warnings = envelope["warnings"]
        complete = not envelope["coverage"]["calendar_truncated"]
        source_flags = self.data.official.reindex(frame.index).source
        if official and source_flags.astype("string").str.startswith("csindex_backfill").fillna(False).any():
            warnings.append("931723 此区间包含指数发布前回算记录。")
        eq = metric_summary(frame.return_1, complete)
        index = metric_summary(frame.official_return, complete) if official else None
        benchmark = metric_summary(frame.benchmark_return, complete)
        if benchmark["valid_days"] != len(frame):
            warnings.append("宽基覆盖不足，整段同期相对收益为空。")
            if envelope["status"] == "ok":
                envelope["status"] = "partial"
        if official and eq["valid_days"] != len(frame):
            warnings.append("部分官方指数交易日没有可比的沪深成员等权收益。")
            if envelope["status"] == "ok":
                envelope["status"] = "partial"
        rel_column = "official_relative_return" if primary == "official_return" else "relative_return"
        shared = frame.dropna(subset=[rel_column])
        ordered = shared[rel_column].abs().sort_values(ascending=False, kind="stable")
        key_day = None
        if not ordered.empty:
            day = ordered.index[0]
            key_day = {"date": iso(day), "basis": primary, "return_1": number(frame.at[day, primary]),
                       "benchmark_return": number(frame.at[day, "benchmark_return"]),
                       "relative_return": number(frame.at[day, rel_column]),
                       "breadth_up": number(frame.at[day, "breadth_up"]),
                       "return_n": number(frame.at[day, "return_n"])}
        base = benchmark["period_return"]
        relative = {}
        for label, stats in (("equal_weight", eq), ("official_index", index)):
            value = stats["period_return"] if stats else None
            relative[label] = None if value is None or base is None else value - base
        envelope.update(equal_weight=eq, official_index=index, benchmark=benchmark, relative=relative,
                        key_day=key_day, official_backfill_days=int(source_flags.astype("string").str.startswith(
                            "csindex_backfill").fillna(False).sum()),
                        daily=rows(frame[[*MARKET_FIELDS, "volume_shares_n", "amount_cny_n"]]))
        return envelope

    def structure(self, start_date, end_date):
        frame = self.selected(start_date, end_date)
        envelope = self.envelope("market_structure", start_date, end_date, frame, "breadth_up",
                                 {"calendar", "early_calendar", "members", "opt_prices", "panel", "price_inventory"})
        metrics = {key: number(frame[key].mean()) for key in STRUCTURE_FIELDS if key != "excluded_bj_members"}
        envelope.update(metrics=metrics, min_price_coverage=number(frame.return_coverage.min()),
                        daily=rows(frame[list(STRUCTURE_FIELDS)]))
        return envelope
