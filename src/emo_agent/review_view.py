"""Local research workflow for scanning, checking and exporting historical cases."""
from datetime import date

import pandas as pd
import streamlit as st

from emo_agent.analysis.review import (
    METHOD, SECTORS, SOURCE, SOURCE_URLS, STATES, case_note, load_review_snapshot,
    match_status, return_text, review_case, screen, share,
)

SECTOR_LABELS = {"all": "全部板块", **SECTORS}
SELECTIONS = {"sync": "同向同步", "mixed": "方向分散", "all": "同步与分散"}
PRESETS = {
    "银行历史案例": ("480000", "2021-07-01", "2021-08-31", "sync"),
    "光通信近期样本": ("931723", "2025-01-01", "2026-06-30", "sync"),
}


def _date_span(span):
    return " 至 ".join(span) if span else "无观测"


def summary(result):
    fields = result["coverage"]
    days, qualified, broad, sync = (
        sum(row[key] for row in fields)
        for key in ("trading_days", "eligible_days", "broad_days", "sync_days")
    )
    cols = st.columns(4)
    cols[0].metric("有效观测", f"{qualified:,} / {days:,}" if days else "—",
                   help="合格行业日 / 目录记录的行业日")
    cols[1].metric("广泛升温日", f"{broad:,}" if qualified else "—")
    cols[2].metric("同向同步日", f"{sync:,}" if qualified else "—")
    cols[3].metric("符合当前筛选的事件", f"{len(result['results']):,}" if qualified else "—",
                   help="只计首次进入该状态的交易日。")
    if len(result["results"]) == 0:
        st.info("有有效观测，筛选条件下没有事件首日。" if qualified else
                "这个区间没有合格观测，无法判断是否发生同步。")
    st.caption("结果以冻结目录内的有效观测为准。数据区间之间及区间之外无目录记录。")
    with st.expander("实际覆盖与研究来源", expanded=not qualified):
        st.dataframe(pd.DataFrame([{
            "板块": SECTORS[row["sector"]], "快照可用区间": _date_span(row["available"]),
            "本次实际范围": _date_span(row["actual"]), "合格行业日": row["eligible_days"],
            "目录行业日": row["trading_days"], "同步日": row["sync_days"] if row["eligible_days"] else None,
        } for row in fields]), hide_index=True, width="stretch")
        for warning in result["warnings"]:
            st.caption(warning)
        st.markdown(f"[实验记录]({SOURCE_URLS[SOURCE]}) · [事前规则]({SOURCE_URLS[METHOD]})")


def _contributions(case):
    event = case["event"]
    if event["top_share"] is None:
        st.caption("没有可用的正发帖率增量。")
        return
    text = (f"头部三家公司占正发帖率增量 **{share(event['top_share'])}**。"
            f"剔除后升温广度为 **{share(event['without_top_heat_share'])}**，"
            f"状态变为「{STATES[event['without_top']]}」。")
    if event["hot"] and event["without_top_bearish_among_hot"] is not None:
        text += (f" 剔除后，剩余升温公司中偏空占 {share(event['without_top_bearish_among_hot'])}，"
                 f"偏多占 {share(event['without_top_bullish_among_hot'])}。")
    st.markdown(text)
    if case["contributors"]:
        st.dataframe(pd.DataFrame([{
            "证券代码": row["code"], "发帖率增量（帖/小时）": round(row["post_rate_change"], 3),
            "方向": "偏空" if row["bearish"] else "偏多" if row["bullish"] else "未达同向门槛",
        } for row in case["contributors"]]), width="stretch", hide_index=True)


def _outcome(case):
    st.caption(f"相对基准为{case['benchmark']}。横轴以事件首日为 0，正数为随后交易日。")
    if case["curve"]:
        curve = pd.DataFrame(case["curve"])
        d5 = curve.loc[curve.offset.eq(5)].iloc[0]
        left, right = st.columns(2)
        for side, field, title, unit in (
            (left, "raw", "后五日累计收益", "%"), (right, "relative", "后五日相对收益", " 个百分点"),
        ):
            side.metric(title, return_text(d5[field], unit))
            chart = curve.assign(**{title: curve[field].mul(100)})
            side.line_chart(chart, x="offset", y=title, x_label="距事件的交易日",
                            y_label="累计收益（%）" if field == "raw" else "累计相对收益（百分点）",
                            height=225)
    else:
        st.info("该事件没有完整的价格路径。")
    with st.expander(f"研究对照 · {match_status(case)}", expanded=True):
        if case["checks"]:
            st.caption("各行表示连续应用配对条件后剩余的方向分散候选。")
            st.dataframe(pd.DataFrame(case["checks"].items(), columns=["预定条件", "剩余候选"]),
                         width="stretch", hide_index=True)
        st.caption("曲线展示已发生的行情。单个案例无法估计预测增量。")


def workbench(root):
    st.title("情绪研究工作台")
    st.caption("筛查板块股吧的同步升温，核对贡献公司、历史价格路径和匹配对照。")
    try:
        snapshot = load_review_snapshot(root)
    except ValueError as exc:
        st.warning(str(exc))
        st.markdown(f"可查阅[实验记录]({SOURCE_URLS[SOURCE]})。")
        return

    def choose(preset):
        sector, start, end, state = PRESETS[preset]
        st.session_state.update(research_sector=sector, research_start=date.fromisoformat(start),
                                research_end=date.fromisoformat(end), research_state=state)

    if "research_sector" not in st.session_state:
        if saved := st.session_state.get("research_filters"):
            st.session_state.update(saved)
        else:
            choose("银行历史案例")
    presets = st.columns([1, 1, 3])
    for (name, _), slot in zip(PRESETS.items(), presets):
        slot.button(name, on_click=choose, args=(name,))

    left, start, end, category = st.columns([1.2, 1, 1, 1.35])
    sector = left.selectbox("板块", SECTOR_LABELS, format_func=SECTOR_LABELS.get, key="research_sector")
    first = start.date_input("开始日期", key="research_start")
    last = end.date_input("结束日期", key="research_end")
    state = category.selectbox("事件类型", SELECTIONS, format_func=SELECTIONS.get, key="research_state")
    st.session_state.research_filters = {key: st.session_state[key] for key in
                                         ("research_sector", "research_start", "research_end", "research_state")}
    try:
        result = screen(snapshot, first.isoformat(), last.isoformat(), sector, state)
    except ValueError as exc:
        st.warning(str(exc))
        return
    summary(result)
    options = {(r["sector"], r["date"]): f"{r['date']} · {SECTORS[r['sector']]} · {STATES[r['state']]}"
               for r in result["results"]}
    if not options:
        return

    st.divider()
    st.subheader("事件复盘")
    selected = st.selectbox("事件首日", options, format_func=options.get)
    details, outcome = st.tabs(["当日证据", "价格路径与对照"])
    try:
        case = review_case(snapshot, *selected)
    except ValueError as exc:
        st.warning(str(exc))
        return
    with details:
        event = case["event"]
        st.markdown(f"**{options[selected]}**")
        st.write(f"有效公司 {event['valid']}/{event['expected']}，"
                 f"升温 {event['hot']}/{event['valid']}。"
                 f"升温公司中有 {event['bearish']} 家偏空、{event['bullish']} 家偏多。")
        _contributions(case)
    with outcome:
        _outcome(case)
    st.download_button("下载复盘笔记", case_note(case, result),
                       file_name=f"EMO-review-{selected[0]}-{selected[1]}.md",
                       mime="text/markdown", on_click="ignore")
