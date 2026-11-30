"""Same-session evidence for a historical optical-communications market review."""
import pandas as pd

from .loader import date_pair, number, period, records

WEEKLY_NAME = "build_sector_weekly_review"
WEEKLY_FIELDS = ("date", "sector_return", "benchmark_return", "relative_return", "breadth_up", "breadth_n")


def _attention(data, days, headline):
    sentiment = data.index_daily[["date", "net_sentiment", "post_heat_20"]]
    joined = days.merge(sentiment, on="date", how="left", validate="one_to_one")
    observed = joined.dropna(subset=["net_sentiment", "post_heat_20", "breadth_up"])
    market_gap = ((observed.net_sentiment.gt(0) & observed.breadth_up.le(.40)) |
                  (observed.net_sentiment.lt(0) & observed.breadth_up.ge(.60)))
    candidates = observed[observed.post_heat_20.gt(0) & market_gap &
                          observed.relative_return.notna()]
    ranked = candidates[~candidates.date.eq(headline)].sort_values(
        ["post_heat_20", "date"], ascending=[False, True])
    info = {"observed_days": len(observed), "candidates": len(candidates),
            "overlaps_headline": bool(candidates.date.eq(headline).any()), "lead": None}
    if ranked.empty:
        return info
    top = ranked.iloc[0]
    company = data.company_daily
    expected = company[company.date.eq(top.date) & company.member_at_cutoff]
    available = expected.dropna(subset=["post_heat_20", "net_sentiment"])
    hot = available[available.post_heat_20.gt(0)]
    aligned = int((hot.net_sentiment * top.net_sentiment > 0).sum())
    eligible = len(available) >= 20 and len(available) * 5 >= len(expected) * 3
    broad = len(hot) * 3 >= len(available)
    directional = aligned * 5 >= len(hot) * 3
    info["lead"] = {
        "date": top.date.date().isoformat(), "member_count": len(expected),
        "available": len(available), "heated": len(hot), "aligned": aligned,
        "coverage_pass": eligible, "breadth_pass": broad, "direction_pass": directional,
        "confirmed": eligible and broad and directional,
        "net_sentiment": number(top.net_sentiment), "post_heat_20": number(top.post_heat_20),
        "breadth_up": number(top.breadth_up),
    }
    return info


def build_sector_weekly_review(data, start_date, end_date, *, include_sentiment=False):
    first, last = date_pair(start_date, end_date)
    if (last - first).days > 6:
        raise ValueError("周报试点每次查询至多七个自然日。")
    inputs = ["index_prices", "market_prices", "context_daily"]
    prices = data.index_prices[["date", "close", "source"]].rename(columns={"close": "sector_close"})
    market = data.market_prices[["date", "close"]].rename(columns={"close": "benchmark_close"})
    frame = prices.merge(market, on="date", how="left", validate="one_to_one").sort_values("date")
    frame["sector_return"] = frame.sector_close.pct_change(fill_method=None)
    frame["benchmark_return"] = frame.benchmark_close.pct_change(fill_method=None)
    frame["relative_return"] = frame.sector_return - frame.benchmark_return
    frame = frame.merge(data.context_daily[["date", "breadth_up", "breadth_n"]],
                        on="date", how="left", validate="one_to_one")
    days = frame[frame.date.between(first, last)]
    common = days.dropna(subset=["sector_return", "benchmark_return"])
    ranked = common.assign(deviation=common.relative_return.abs()).sort_values(
        ["deviation", "date"], ascending=[False, True])
    key_day = ranked.iloc[0].date if len(ranked) else None
    count = {"price_days": len(days), "common_days": len(common),
             "breadth_days": int(days.breadth_up.notna().sum())}
    weekly = {"sector": None, "benchmark": None, "relative": None}
    if len(days) and len(common) == len(days):
        for label in ("sector", "benchmark"):
            weekly[label] = number((1 + common[f"{label}_return"]).prod() - 1)
        weekly["relative"] = weekly["sector"] - weekly["benchmark"]
    notices = []
    min_date, max_date = prices.date.min(), prices.date.max()
    if last < min_date or first > max_date:
        notices.append("所选区间超出指数快照覆盖，实际交易与周收益不可判断。")
    elif days.empty:
        notices.append("所选区间位于快照覆盖内，未记录指数交易日，无法计算周收益。")
    elif len(common) != len(days):
        notices.append("存在同期价格或起始锚点缺失，无法给出整周收益。")
    if count["breadth_days"] < count["price_days"]:
        notices.append("部分交易日缺少成分股广度。")
    if days.source.eq("csindex_backfill").any():
        notices.append("包含指数发布前回算行情。")
    if len(days) and (first < min_date or last > max_date):
        notices.append("查询跨出快照覆盖，周收益仅代表实际有记录的交易日。")
    result = {
        "tool": WEEKLY_NAME, "requested": [start_date, end_date], "actual": period(days), "coverage": count,
        "market": weekly, "key_day": records(ranked.head(1)[list(WEEKLY_FIELDS)])[0] if len(ranked) else None,
        "daily": records(days[list(WEEKLY_FIELDS)]), "notices": notices,
        "sources": {key: data.sources[key] for key in inputs},
    }
    if include_sentiment:
        result["attention"] = _attention(data, days, key_day)
        result["sources"].update({key: data.sources[key] for key in ("index_daily", "company_daily")})
    return result
