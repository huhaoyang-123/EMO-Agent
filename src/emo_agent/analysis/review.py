"""Read the fixed, audited synchrony experiment for historical case review."""
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import pandas as pd

from emo_agent.audit import safe_path
from .loader import DataError, read_json

SECTORS = {"280000": "汽车", "330000": "家电", "480000": "银行", "931723": "光通信"}
STATES = {
    "bearish_sync": "同向偏空", "bullish_sync": "同向偏多", "mixed": "升温、方向分散",
    "broad_unspecified": "广泛升温、方向未达到分类门槛", "ordinary": "未达升温门槛",
    "uncertain": "覆盖不足",
}
SYNC = ("bearish_sync", "bullish_sync")
BROAD = (*SYNC, "mixed", "broad_unspecified")
RUN_ID = "sentiment_synchrony_v1_cutoff_fixed"
SOURCE = "docs/records/2026-11-29-sentiment-synchrony-results.md"
METHOD = "docs/records/2026-11-29-sentiment-synchrony-freeze.md"
SOURCE_REVISION = "738f1ef895d20c5b5537fca0478f05c94bcedaaa"
SOURCE_URLS = {path: f"https://github.com/huhaoyang-123/EMO-Agent/blob/{SOURCE_REVISION}/{path}"
               for path in (SOURCE, METHOD)}
LIMIT = "股吧统计反映帖子表达，无法确定独立投资者人数或共同判断。真实首次可得时间尚未核实。"
PANEL = "state_days.csv"
STEPS = {
    "same_halfyear": "同板块、同半年并具完整路径",
    "date_gap": "间隔至少 20 个交易日",
    "matched_heat": "升温广度接近",
    "matched_relative": "事前五日相对收益接近",
    "matched_benchmark": "事前五日基准收益接近",
    "matched_volatility": "事前波动率接近",
}
DATASETS = {
    PANEL: ("vintage", "sector", "date", "state", "entry", "retained", "valid", "expected",
            "hot", "bearish", "bullish", "heat_share", "top_share", "without_top",
            "without_top_heat_share", "without_top_bearish_among_hot", "without_top_bullish_among_hot"),
    "contributors.csv": ("sector", "date", "code", "post_rate_change", "hot", "bullish", "bearish"),
    "price_paths.csv": ("sector", "date", *(f"{kind}_{offset}" for kind in ("raw", "relative")
                                           for offset in range(-5, 21))),
    "matching_feasibility.csv": ("sector", "date", *STEPS),
    "primary_pairs.csv": ("sector", "sync_date", "control_date"),
    "optical_pairs.csv": ("sector", "sync_date", "control_date"),
}


@dataclass(frozen=True)
class ReviewSnapshot:
    folder: Path
    hashes: dict
    days: pd.DataFrame


def _read(folder, name, expected):
    try:
        raw = safe_path(folder, name).read_bytes()
    except (OSError, ValueError) as exc:
        raise DataError(f"复盘快照缺少 {name}。请按数据准备说明恢复冻结快照。") from exc
    if sha256(raw).hexdigest() != expected:
        raise DataError(f"复盘快照的 {name} 与冻结版本不一致。")
    return raw


def _table(folder, hashes, name):
    raw = _read(folder, name, hashes[name])
    columns = DATASETS[name]
    return pd.read_csv(BytesIO(raw), usecols=list(columns),
                       dtype={key: str for key in ("sector", "code", "date", "control_date", "sync_date")
                              if key in columns})


def load_review_snapshot(root):
    folder = safe_path(root, f"outputs/{RUN_ID}")
    hashes = read_json(root / "configs/review_snapshot_v1.json")
    if set(hashes) != set(DATASETS):
        raise DataError("复盘快照的清单不完整。")
    return ReviewSnapshot(folder, hashes, _table(folder, hashes, PANEL))


def _records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=15))


def screen(snapshot, start_date, end_date, sector="all", episode_state="sync"):
    """Count coverage by vintage and list transitions using only the pre-price ledger."""
    if sector not in (*SECTORS, "all") or episode_state not in ("sync", "mixed", "all"):
        raise ValueError("未知的板块或事件类别。")
    try:
        first, last = (date.fromisoformat(value) for value in (start_date, end_date))
        if first.isoformat() != start_date or last.isoformat() != end_date or first > last:
            raise ValueError
    except ValueError as exc:
        raise ValueError("请填写有效日期，且开始日期不得晚于结束日期。") from exc

    days = snapshot.days
    scope = days if sector == "all" else days[days.sector.eq(sector)]
    selected = scope[scope.date.between(start_date, end_date)]
    states = (*SYNC, "mixed") if episode_state == "all" else SYNC if episode_state == "sync" else ("mixed",)
    episodes = selected[selected.entry & selected.state.isin(states)].sort_values(["date", "sector"])
    coverage = []
    for (code, vintage), available in scope.groupby(["sector", "vintage"]):
        observed = selected[selected.sector.eq(code) & selected.vintage.eq(vintage)]
        coverage.append({
            "sector": code, "vintage": vintage, "available": [available.date.min(), available.date.max()],
            "actual": [observed.date.min(), observed.date.max()] if len(observed) else None,
            "trading_days": len(observed), "eligible_days": int(observed.state.ne("uncertain").sum()),
            "broad_days": int(observed.state.isin(BROAD).sum()),
            "sync_days": int(observed.state.isin(SYNC).sum()),
            "sync_entries": int((observed.entry & observed.state.isin(SYNC)).sum()),
        })
    cautions = [LIMIT]
    if not sum(row["eligible_days"] for row in coverage):
        cautions.append("所选区间没有合格观测，无法判断是否发生同步。")
    cautions.append("仅在各行所列的历史区间有观测。区间之间及区间之外无目录数据。")
    return {
        "tool": "screen_sentiment_synchrony", "requested": [start_date, end_date], "sector": sector,
        "episode_state": episode_state, "coverage": coverage,
        "results": _records(episodes), "warnings": cautions, "snapshot": RUN_ID, "sources": [SOURCE, METHOD],
    }


def review_case(snapshot, sector, case_date):
    """Return a frozen case with observed prices and the historical match funnel."""
    days = snapshot.days
    candidate = days.loc[days.sector.eq(sector) & days.date.eq(case_date) &
                         days.entry & days.state.isin((*SYNC, "mixed"))]
    if len(candidate) != 1:
        raise ValueError("所选日期没有事件首日记录。")

    def read(name):
        return _table(snapshot.folder, snapshot.hashes, name)

    def case_rows(name):
        table = read(name)
        return table[table.sector.eq(sector) & table.date.eq(case_date)]

    event = _records(candidate)[0]
    path = {}
    path_rows = case_rows("price_paths.csv")
    if len(path_rows):
        path = _records(path_rows)[0]
    curve = [{"offset": day, "raw": path.get(f"raw_{day}"), "relative": path.get(f"relative_{day}")}
             for day in range(-5, 21)] if path else []
    checks = _records(case_rows("matching_feasibility.csv")) if event["state"] in SYNC else []
    matches = None
    if checks:
        matches_table = read("optical_pairs.csv" if sector == "931723" else "primary_pairs.csv")
        matches = matches_table.loc[matches_table.sector.eq(sector) &
                                    matches_table.sync_date.eq(case_date), "control_date"].tolist()
    return {
        "event": event, "curve": curve, "contributors": _records(case_rows("contributors.csv")),
        "checks": {STEPS[key]: checks[0][key] for key in STEPS} if checks else None,
        "matches": matches,
        "benchmark": "中证全指" if sector == "931723" else
        "其余两个试点行业的日收益等权复合",
    }


def share(value):
    return "无数据" if value is None else f"{value:.1%}"


def return_text(value, unit):
    return "无数据" if pd.isna(value) else f"{100 * value:+.2f}{unit}"


def match_status(case):
    dates = case["matches"]
    return ("无可用的配对审计" if dates is None else
            "、".join(dates) if dates else "无合格对照")


def case_note(case, result):
    """Export the selected case and its screening context without an LLM."""
    event = case["event"]
    title = f"{SECTORS[event['sector']]} {event['date']} 股吧情绪复盘"
    scope = " 至 ".join(result["requested"])
    lines = [
        f"# {title}", "",
        f"- 筛查区间 {scope}。快照 `{result['snapshot']}`。",
        f"- 当日状态「{STATES[event['state']]}」。有效公司 {event['valid']}/{event['expected']}，"
        f"升温 {event['hot']}/{event['valid']}（{share(event['heat_share'])}），"
        f"升温公司中偏多 {event['bullish']} 家、偏空 {event['bearish']} 家。",
    ]
    if event["top_share"] is not None:
        lines.append(f"- 头部三家公司占正发帖率增量 {share(event['top_share'])}。"
                     f"剔除后升温广度为 {share(event['without_top_heat_share'])}，"
                     f"状态「{STATES[event['without_top']]}」。")
    if codes := [row["code"] for row in case["contributors"]]:
        lines.append(f"- 发帖率增量最大的公司为 {'、'.join(codes)}。")
    lines.extend(["", "## 价格路径与对照", "",
                  f"相对基准为{case['benchmark']}。配对结果为「{match_status(case)}」。"
                  "事件后的数字用于历史复盘。"])
    if case["checks"]:
        lines.extend(["", *(f"- {label}通过 {n} 个" for label, n in case["checks"].items())])
    if case["curve"]:
        lines.extend(["", "| 相对事件的交易日 | 累计收益 | 相对基准 |",
                      "|---:|---:|---:|"])
        for row in case["curve"]:
            lines.append(f"| {row['offset']:+d} | {return_text(row['raw'], '%')} | "
                         f"{return_text(row['relative'], ' 个百分点')} |")
    else:
        lines.extend(["", "该事件没有完整的价格路径。"])
    lines.extend(["", "## 查询覆盖与数据依据", ""])
    for item in result["coverage"]:
        lines.append(f"- {SECTORS[item['sector']]}／{item['available'][0]} 至 {item['available'][1]}，"
                     f"筛查区间实际观测 {' 至 '.join(item['actual']) if item['actual'] else '无'}，"
                     f"合格 {item['eligible_days']}/{item['trading_days']} 个目录交易日。")
    lines.extend(["", *result["warnings"], "",
                  f"[实验记录]({SOURCE_URLS[SOURCE]}) · [事前规则]({SOURCE_URLS[METHOD]})", ""])
    return "\n".join(lines)
