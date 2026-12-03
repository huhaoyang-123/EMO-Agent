"""Unified local Streamlit entry point for historical industry research."""
import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from emo_agent.agent.client import create_client, deepseek_settings
from emo_agent.agent.orchestrator import MAX_QUESTION_CHARS
from emo_agent.analysis.loader import DataError, config_at, read_json
from emo_agent.audit import safe_path
from emo_agent.research.data import REGISTRY_PATH, IndustryStore
from emo_agent.research.report import TITLES
from emo_agent.research.tools import ResearchTools
from emo_agent.research.workflow import FULL, Request, answer, build_report

EXAMPLES = (
    "复盘光通信 2025-07-14 至 2025-07-18",
    "比较汽车、家用电器、银行和光通信 2025 年第三季度",
    "银行 2021 年 7 月的股吧讨论和情绪",
    "历史实验是否支持用股吧情绪预测涨跌？",
)


def _versions(root):
    config_path = root / REGISTRY_PATH
    config = read_json(config_path)
    entries = list(config["sources"].values())
    snapshots = entries + [item["fallback"] for item in entries if "fallback" in item]
    paths = [config_path, *(safe_path(root, item["path"]) for item in snapshots)]
    return tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size) if path.is_file()
                 else (str(path), None, None) for path in paths)


def _chart(result):
    daily = result.get("daily")
    if result["tool"] not in {"market_review", "market_structure", "investor_activity"} or not daily:
        return
    frame = pd.DataFrame(daily)
    columns = {
        "market_review": {"return_1": "沪深成员日等权", "official_return": "光通信官方指数 931723",
                          "benchmark_return": "宽基中证全指 000985"},
        "market_structure": {"breadth_up": "上涨比例", "breadth_down": "下跌比例", "breadth_flat": "平盘比例"},
        "investor_activity": {"net_sentiment": "净情绪", "activity_coverage": "股吧公司覆盖"},
    }[result["tool"]]
    series = []
    for column, label in columns.items():
        values = frame[column].astype(float)
        if values.notna().any():
            series.append(pd.DataFrame({"date": pd.to_datetime(frame.date), "value": values, "series": label,
                                        "segment": values.isna().cumsum()}).dropna(subset=["value"]))
    if not series:
        return
    chart = alt.Chart(pd.concat(series)).mark_line(point=True).encode(
        x=alt.X("date:T", title="交易日"), y=alt.Y("value:Q", title="日值", axis=alt.Axis(format="%")),
        color=alt.Color("series:N", title="口径"), detail="segment:N",
        tooltip=[alt.Tooltip("date:T", title="日期", format="%Y-%m-%d"), alt.Tooltip("series:N", title="口径"),
                 alt.Tooltip("value:Q", title="数值", format=".2%")],
    )
    st.altair_chart(chart, width="stretch")


def _report(report, index):
    st.markdown(report["markdown"])
    if not report.get("evidence"):
        return
    for entry in report["evidence"]:
        result = entry["result"]
        local_label = result.get("industry")
        with st.expander(f"{entry['id']} · {TITLES[result['tool']]}" + (f" · {local_label}" if local_label else "")):
            _chart(result)
            if result.get("company_daily"):
                st.dataframe(result["company_daily"], width="stretch", hide_index=True)
            st.json(entry, expanded=False)
    md, evidence = st.columns(2)
    report_id = report["report_id"]
    md.download_button("下载复盘 Markdown", report["markdown"], file_name=report_id + ".md",
                       mime="text/markdown", key=f"md_{index}")
    evidence.download_button("下载复盘与证据 JSON", json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2),
                             file_name=report_id + ".json", mime="application/json", key=f"json_{index}")


def main():
    st.set_page_config(page_title="EMO-Agent 行业历史复盘", page_icon="📈", layout="wide")
    st.title("EMO-Agent 行业历史复盘")
    st.caption("光通信、汽车、家用电器、银行")
    root = Path(os.getenv("EMO_AGENT_DATA_ROOT", str(Path.cwd()))).resolve()
    try:
        version = _versions(root)
        if st.session_state.get("industry_version") != version:
            st.session_state.research_tools = ResearchTools(IndustryStore(root))
            st.session_state.industry_version = version
            st.session_state.pop("research_context", None)
        research = st.session_state.research_tools
        config = config_at(root)
    except (DataError, OSError, ValueError, TypeError, KeyError):
        st.error("无法读取行业注册表或 Agent 配置，请检查仓库数据根目录。")
        return
    history = st.session_state.setdefault("reports", [])
    context = st.session_state.get("research_context", {})
    labels = {key: spec.name for key, spec in research.store.industries.items()}
    configured_key, configured_model = deepseek_settings(root)
    with st.sidebar:
        st.header("本地研究")
        use_model = st.checkbox("使用 DeepSeek 排列报告重点", value=False)
        if use_model:
            key = st.text_input("DeepSeek API 密钥", type="password", help="留空时使用本项目环境配置。")
            model = st.text_input("DeepSeek 模型", value=configured_model or config["model"])
            effective_key = key.strip() or configured_key
            st.caption("联网规划只发送本次问题和可选栏目。计算、证据和历史留在本机。")
            if not effective_key:
                st.info("密钥未配置，将在本地生成报告。")
        else:
            effective_key, model = "", None
        if st.button("查看数据覆盖"):
            try:
                st.session_state.inventory = research.store.inventory()
            except (ValueError, OSError):
                st.warning("无法完整核对本地行业快照。")
        for item in st.session_state.get("inventory", []):
            with st.expander(item["name"]):
                st.write(f"公司日 {item['company_rows']:,}，官方指数 {item['official_index_days']:,} 日，"
                         f"宽基 {item['benchmark_days']:,} 日")
                for first, last in item["company_windows"]:
                    st.caption(f"登记区间 {first} 至 {last}")
                for warning in item["warnings"]:
                    st.info(warning)
        if st.button("清空本次会话"):
            history.clear()
            st.session_state.pop("research_context", None)
            st.rerun()

    with st.expander("按行业和日期复盘"):
        with st.form("review_scope"):
            chosen = st.multiselect("行业", list(labels), format_func=labels.__getitem__,
                                    default=context.get("industries") or ["optical"])
            first_col, last_col = st.columns(2)
            first = first_col.date_input("开始日期", value=pd.Timestamp(context.get("start_date") or "2025-07-14"))
            last = last_col.date_input("结束日期", value=pd.Timestamp(context.get("end_date") or "2025-07-18"))
            include = st.checkbox("包含股吧讨论和情绪", value=True)
            submitted = st.form_submit_button("生成历史复盘", type="primary")

    examples = st.selectbox("示例问题", EXAMPLES, index=None, placeholder="选择一条示例")
    use_example = st.button("运行示例", disabled=examples is None)
    for index, entry in enumerate(history):
        with st.chat_message("user"):
            st.text(entry["question"])
        with st.chat_message("assistant"):
            _report(entry["report"], index)
    typed = st.chat_input("输入历史复盘、横向比较或追问", max_chars=MAX_QUESTION_CHARS)
    question = typed or (examples if use_example else None)
    if not (question or submitted):
        return
    if submitted:
        question = "、".join(labels[key] for key in chosen) + f" {first} 至 {last}"
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        with st.spinner("正在核对数据并生成报告…"):
            if submitted:
                if not chosen:
                    report = {"markdown": "请至少选择一个行业。", "context": context}
                else:
                    sections = FULL if include else tuple(key for key in FULL if key != "investor_activity")
                    if len(chosen) > 1:
                        sections = ("compare_industries", *sections)
                    try:
                        report = build_report(research, Request(tuple(chosen), str(first), str(last), sections),
                                              context=context)
                    except ValueError as exc:
                        report = {"markdown": str(exc), "context": context}
            elif effective_key:
                with create_client(config, api_key=effective_key) as client:
                    report = answer(question, research, context=context, client=client, config=config, model=model.strip())
            else:
                report = answer(question, research, context=context)
            if report.get("planner") == "local_fallback":
                st.caption("联网规划未完成，已在本地生成报告。")
        _report(report, len(history))
        history.append({"question": question, "report": report})
        del history[:-8]
        st.session_state.research_context = report["context"]


if __name__ == "__main__":
    main()
