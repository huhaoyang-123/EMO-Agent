"""Tool-routed pilot report with locally rendered facts and evidence-bound emphasis."""
import json

from emo_agent.analysis.weekly import WEEKLY_NAME

from .orchestrator import ask
from .schemas import WEEKLY_TOOL

PROMPT = """你为研究员准备中证光通信主题指数 931723 的历史市场周报。先调用周报工具，参数必须是用户的历史区间。
只支持一个不超过七个自然日的区间，不得替换标的、不擅自延长区间。工具内数字为权威数据。
工具完成后，使用 JSON 选择报告重点与下一步，格式 {"focus":"market","next":"breadth"}。
focus 为 market（整周相对表现）或 session（最大偏离交易日）。next 为 breadth（先核对成分股分布）、
benchmark（先核对同期基准）、attention（仅在 attention.lead.confirmed 为真时核对股吧观察）或 none。
缺行情或范围不支持时也按实际工具证据处理。仅返回合法 JSON，不输出其他文本。"""

FOLLOW_UP = {
    "breadth": "建议核查关键日涨跌分布和表现突出的成分股。归因需要指数权重及成分贡献。",
    "benchmark": "建议核查同一交易日的宽基走势及比较口径。",
    "attention": "建议核查所列股吧观察对应的公司和公开披露。",
    "none": None,
}


def _percent(value, scale="%"):
    return "无数据" if value is None else f"{100 * value:+.2f}{scale}"


def render_weekly(text, results):
    evidence = next((item for item in reversed(results) if item["tool"] == WEEKLY_NAME and
                     "error" not in item), None)
    if evidence is None:
        return "本轮没有生成周报。请提供一个光通信历史周区间，或检查工具状态。"
    focus, follow = "market", "none"
    attention = evidence.get("attention")
    confirmed = attention and attention["lead"] and attention["lead"]["confirmed"]
    try:
        decision = json.loads(text or "")
        if not isinstance(decision, dict) or set(decision) != {"focus", "next"}:
            raise ValueError
        choice, action = decision["focus"], decision["next"]
        if choice not in ("market", "session") or not isinstance(action, str) or action not in FOLLOW_UP:
            raise ValueError
        if action == "attention" and not confirmed:
            raise ValueError
        focus, follow = choice, action
        evidence["model_selection_valid"] = True
    except ValueError:
        evidence["model_selection_valid"] = False
    market = evidence["market"]
    key_day = evidence["key_day"]
    start, end = evidence["requested"]
    actual = " 至 ".join(evidence["actual"]) if evidence["actual"] else "无指数日记录"
    coverage = evidence["coverage"]
    body = [f"## 光通信周报 · {start} 至 {end}", "",
            f"实际覆盖 {actual}。指数 {coverage['price_days']} 日、同期收益 {coverage['common_days']} 日、"
            f"成分股广度 {coverage['breadth_days']} 日。", ""]
    summary = [f"**周度相对表现。** 光通信 {_percent(market['sector'])}，"
               f"中证全指 {_percent(market['benchmark'])}，相差 {_percent(market['relative'], ' 个百分点')}。"]
    if key_day:
        session = (f"**关键交易日 {key_day['date'][:10]}。** 光通信 {_percent(key_day['sector_return'])}，"
                   f"中证全指 {_percent(key_day['benchmark_return'])}，"
                   f"两者相差 {_percent(key_day['relative_return'], ' 个百分点')}。")
        if key_day["breadth_up"] is not None:
            session += f"上涨占比 {key_day['breadth_up']:.1%}（{key_day['breadth_n']:.0f} 家有观测）。"
        else:
            session += "缺少该日的成分股广度。"
        summary.insert(0 if focus == "session" else 1, session)
    body.extend(summary)
    if attention is not None:
        if confirmed:
            row = attention["lead"]
            body.append(f"**额外股吧观察 {row['date']}。** 当日上涨占比 {row['breadth_up']:.1%}，"
                        f"净情绪 {_percent(row['net_sentiment'])}。"
                        f"{row['heated']}/{row['available']} 家有观测公司较自身历史升温，"
                        f"其中 {row['aligned']} 家与板块净情绪同向。此为按统计时段对齐的同期观察。")
        else:
            body.append("该周未得到核验通过的额外股吧线索。" if attention["observed_days"] else
                        "股吧与市场广度没有同期有效观测。")
    if (follow == "attention" and confirmed) or (follow in ("benchmark", "breadth") and key_day):
        body.append(FOLLOW_UP[follow])
    body.extend(evidence["notices"])
    body.extend(["周收益纳入周首前一交易日收盘锚点。关键日按同期日收益差绝对值排名。",
                 "数据依据：" + " · ".join(f"`{path}`" for path in evidence["sources"].values())])
    return "\n\n".join(body)


def ask_weekly_report(question, registry, client, config, *, model=None):
    return ask(question, registry, client, config, model=model, tools=[WEEKLY_TOOL],
               prompt=PROMPT, render=render_weekly)
