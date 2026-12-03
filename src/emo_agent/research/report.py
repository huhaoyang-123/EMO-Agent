"""Markdown rendering from validated tool evidence only."""
from .metrics import ACTIVITY

TITLES = {
    "market_review": "行情和关键交易日", "market_structure": "市场内部结构", "company_analysis": "公司与成分股",
    "investor_activity": "股吧关注与情绪", "find_anomalies": "统计异常候选", "compare_industries": "行业横向比较",
    "research_evidence": "已完成的研究", "prediction_status": "预测资格和因子研究",
}
STATUS = {"ok": "可用", "partial": "部分可用", "unavailable": "暂无可用结果",
          "no_sessions": "快照内无交易日", "error": "本项执行失败"}
METRIC_LABELS = {
    "period_return": "区间复合收益", "volatility": "日收益波动", "contribution": "等权收益贡献",
    "volume_shares": "成交股数", "amount_cny": "成交额（元）", "float_value_cny": "流通市值（元）",
    "volume_heat_20": "相对成交量", "log_post_rate": "绝对讨论活跃度", "post_heat_20": "相对讨论热度",
    "net_sentiment": "净情绪", "sentiment_change_5": "净情绪变化", "return_1": "沪深成员等权日收益",
    "relative_return": "沪深成员等权相对日收益", "official_return": "931723 日收益",
    "official_relative_return": "931723 相对日收益", "breadth_up": "上涨比例", "return_dispersion": "日收益离散",
}


def _display(value, unit="number"):
    if value is None:
        return "暂无"
    if unit == "percent":
        return f"{value:.2%}"
    if unit == "pp":
        return f"{value * 100:+.2f} 个百分点"
    return f"{value:,.0f}" if isinstance(value, int) or abs(value) >= 1000 else f"{value:.4g}"


def _size(value):
    return f"{value:,.0f}" if value is not None else "暂无"


def _period(period):
    return " 至 ".join(period) if period else "暂无"


def _table(columns, values):
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |",
             *["| " + " | ".join(row) + " |" for row in values]]
    return ["\n".join(lines)]


def _market(result, evidence):
    output = []
    metrics = [("equal_weight", "沪深历史成员日等权"), ("official_index", "光通信官方指数 931723"),
               ("benchmark", "宽基中证全指 000985")]
    for key, name in metrics:
        row = result[key]
        if row is None:
            continue
        delta = result["relative"].get(key)
        output.append(f"- {name} 累计收益 **{_display(row['period_return'], 'percent')}**，"
                      f"日收益波动 {_display(row['volatility'], 'percent')}，有效 {row['valid_days']} 日。"
                      + (f"相对宽基 {_display(delta, 'pp')}。" if key != "benchmark" else "")
                      + f" [{evidence}]")
    daily = result["daily"]
    valid_amounts = [row["amount_cny"] for row in daily if row["amount_cny"] is not None]
    valid_volumes = [row["volume_shares"] for row in daily if row["volume_shares"] is not None]
    if valid_amounts or valid_volumes:
        mean_amount = sum(valid_amounts) / len(valid_amounts) if valid_amounts else None
        mean_volume = sum(valid_volumes) / len(valid_volumes) if valid_volumes else None
        output.append(f"- 完整覆盖日的沪深成员日均成交额 {_size(mean_amount)} 元（{len(valid_amounts)} 日），"
                      f"日均成交量 {_size(mean_volume)} 股（{len(valid_volumes)} 日）。 [{evidence}]")
    if day := result["key_day"]:
        basis = METRIC_LABELS[day["basis"]]
        output.append(f"- **关键交易日 {day['date']}**。按{basis}与宽基的差值绝对值筛选。"
                      f"当日差 {_display(day['relative_return'], 'pp')}，"
                      f"上涨比例 {_display(day['breadth_up'], 'percent')}（{_size(day['return_n'])} 家有收益）。 [{evidence}]")
    return output


def _details(result, evidence, labels):
    name = result["tool"]
    if name == "market_review":
        return _market(result, evidence)
    if name == "market_structure":
        stats = result["metrics"]
        return [f"日均上涨 {_display(stats['breadth_up'], 'percent')}、平盘 {_display(stats['breadth_flat'], 'percent')}、"
                f"下跌 {_display(stats['breadth_down'], 'percent')}。日均横截面离散 "
                f"{_display(stats['return_dispersion'], 'percent')}，最低收益覆盖 "
                f"{_display(result['min_price_coverage'], 'percent')}。 [{evidence}]"]
    if name == "company_analysis":
        metric = result["metric"]
        unit = "percent" if metric in {"period_return", "volatility", "net_sentiment", "sentiment_change_5"} else "number"
        if metric == "contribution":
            unit = "pp"
        details = [f"指标为 **{METRIC_LABELS[metric]}**，表内覆盖分母为公司在池日。 [{evidence}]"]
        if result["results"]:
            details.extend(_table(("证券", "指标值", "在池日", "有效日", "覆盖"), [
                (row["symbol"], _display(row["value"], unit), str(row["member_days"]), str(row["valid_days"]),
                 _display(row["coverage"], "percent")) for row in result["results"]]))
        if result["full_contribution"] is not None:
            details.append(f"所有有效公司贡献合计 {_display(result['full_contribution'], 'pp')}，"
                           f"同期等权组合收益 {_display(result['portfolio_return'], 'percent')}。 [{evidence}]")
        return details
    if name == "investor_activity":
        relation = result["relation"]
        stats = result["metrics"]
        return [
            f"平均公司观测覆盖 {_display(stats['activity_coverage'], 'percent')}，"
            f"平均时段覆盖 {_display(stats['slot_coverage'], 'percent')}，"
            f"有效观测日的日均帖子 {_size(stats['posts'])}。 [{evidence}]",
            "，".join(f"{METRIC_LABELS[key]} {_display(stats[key], 'percent' if key in ACTIVITY[2:] else 'number')}"
                     f"（日均 {_size(stats[key + '_n'])} 家有效）" for key in ACTIVITY) + f"。 [{evidence}]",
            f"同期配对基于{METRIC_LABELS[relation['market_basis']]}，有效 {relation['n']} 日，"
            f"Pearson 相关 {_display(relation['pearson'])}，价格与净情绪异号 {relation['divergence_days']} 日。 [{evidence}]",
            *([f"异号日期示例 {'、'.join(row['date'] for row in relation['examples'][:5])}。 [{evidence}]"]
              if relation["examples"] else []),
        ]
    if name == "find_anomalies":
        details = [f"{METRIC_LABELS[result['metric']]}以此前 {result['lookback']} 个交易日为基线，"
                   f"绝对 Z 值阈值 {result['threshold']}，得到 {result['count']} 个候选。 [{evidence}]"]
        if result["results"]:
            details.extend(_table(("日期", "指标值", "Z 值"),
                           [(row["date"], _display(row["value"]), _display(row["z"]))
                            for row in result["results"]]))
        return details
    if name == "compare_industries":
        coverage = result["coverage"]
        sorted_names = [*result["ranking"], *(key for key in result["industries"] if key not in result["ranking"])]
        indexed = {row["industry"]: row for row in result["results"]}
        detail = [
            f"{result['method']} 行情共同日 {coverage['valid_days']}/{coverage['calendar_days']}，"
            f"股吧观测共同日 {len(coverage['common_activity_dates'])}。 [{evidence}]",
            *_table(("行业", "共同日复合收益", "日收益波动", "上涨比例", "收益离散", "相对宽基", "股吧公司覆盖"), [
                (labels[key], _display(indexed[key]["period_return"], "percent"), _display(indexed[key]["volatility"], "percent"),
                 _display(indexed[key]["breadth_up"], "percent"), _display(indexed[key]["dispersion"], "percent"),
                 _display(indexed[key]["relative_return"], "pp"), _display(indexed[key]["common_activity_coverage"], "percent"))
                for key in sorted_names]),
        ]
        metric_days = coverage["behavior_metric_dates"]
        detail.extend([
            f"股吧各指标使用分别达标的共同日期。 [{evidence}]",
            *_table(("行业", *(f"{METRIC_LABELS[key]} ({len(metric_days[key])} 日)" for key in ACTIVITY)), [
                (labels[industry], *(_display(indexed[industry][key], "percent" if key in ACTIVITY[2:] else "number")
                                     for key in ACTIVITY)) for industry in sorted_names]),
        ])
        return detail
    if name == "prediction_status":
        return [f"**未生成预测。** {result['horizon']} 个交易日。{result['reason']} [{evidence}]",
                *[f"- {row['id']}（{row['status']}），{row['limits']}" for row in result["registered_models"]],
                *[f"- 待验证 {item}" for item in result["factor_research"]]]
    if name == "research_evidence":
        sections = []
        for row in result["results"]:
            if not row["traceable"]:
                continue
            scope = "、".join(labels.get(key, key) for key in row["scope"]["industries"])
            sections.append(f"### {row['title']} [{evidence}]")
            sections.append(f"适用样本 {scope}。{row['method']} " + " ".join(row["findings"]))
            for metric in row["metrics"]:
                uncertainty = f"，95% 区间 {metric['interval'][0]:+g} 至 {metric['interval'][1]:+g}" if metric["interval"] else ""
                sections.append(f"- {metric['horizon']} 日 {metric['comparison']} {metric['value']:+g} "
                                f"{metric['unit']}{uncertainty}。")
            sections.append(" ".join(row["limits"]))
            sections.append("来源 " + " · ".join(
                f"`{src['git_ref'][:8]}:{src['path']}`" if src.get("git_ref")
                else f"`{src['path']}`" for src in row["sources"] if src["state"] != "missing"))
        return sections
    return []


def render_report(report, labels):
    request = report["request"]
    industries = request["industries"]
    title = "、".join(labels.get(key, key) for key in industries) if industries else "研究证据"
    if request["start_date"] is not None:
        title += " · " + _period([request["start_date"], request["end_date"]])
    sections = [f"# {title}", f"报告 {report['report_id']} · {STATUS[report['status']]}"]
    lead = next((entry for entry in report["evidence"] if entry["result"]["tool"] in {"market_review", "compare_industries"}
                 and entry["result"]["status"] != "error"), None)
    if lead is not None:
        actual = lead["result"]["actual"]
        coverage = lead["result"]["coverage"]
        sections.append(f"首项行情分析实际覆盖 {_period(actual)}，有效 {coverage['valid_days']}/{coverage['calendar_days']} 个交易日。"
                        f" [{lead['id']}]")
    sources = {}
    for entry in report["evidence"]:
        result, evidence = entry["result"], entry["id"]
        title = TITLES[result["tool"]]
        if result.get("industry") and len(industries) > 1:
            title = labels[result["industry"]] + " · " + title
        block = [f"## {title} [{evidence}]"]
        if coverage := result.get("coverage"):
            block.append(f"{STATUS[result['status']]} · 实际 {_period(result['actual'])} · "
                         f"{coverage['valid_days']}/{coverage['calendar_days']} 个交易日。")
        if result["status"] != "error":
            block.extend(_details(result, evidence, labels))
        block.extend(f"- {warning} [{evidence}]" for warning in result.get("warnings", []))
        sections.append("\n\n".join(block))
        for reference in result.get("sources", {}).values():
            sources.setdefault(reference["path"], []).append(evidence)
    key_days = report["context"].get("key_days", {})
    if key_days and request["start_date"] is not None:
        sections.append("可沿关键日继续问成分股贡献、股吧与行情背离，或指定证券代码查看公司日明细。")
    if sources:
        sections.append("## 数据依据\n" + "\n".join(
            f"- `{path}` " + " ".join(f"[{item}]" for item in dict.fromkeys(ids)) for path, ids in sources.items()))
    return "\n\n".join(sections) + "\n"
