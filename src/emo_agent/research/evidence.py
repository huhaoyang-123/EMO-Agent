"""Reviewed research sources and fail-closed optional prediction status."""
import re

from emo_agent.analysis.loader import DataError, read_json
from emo_agent.audit import safe_path

EVIDENCE = "docs/research_evidence_v1.json"
MODELS = "configs/model_registry_v1.json"
PREDICTION_TOPICS = {"prediction", "attention", "direction", "structure", "limitations"}


def _source(root, row):
    path = safe_path(root, row["path"])
    if revision := row.get("git_ref"):
        if not re.fullmatch(r"[a-f0-9]{40}", revision):
            raise ValueError("研究来源 Git 对象无效。")
        return {**row, "state": "git_snapshot"}
    return {**row, "state": "present" if path.exists() else "missing"}


def research_evidence(root, topic="all"):
    config = read_json(root / EVIDENCE)
    if config["schema_version"] != 1:
        raise DataError("研究证据库版本无效。")
    results = []
    for row in config["records"]:
        category = row["topic"]
        if topic == "prediction":
            allowed = category in PREDICTION_TOPICS
        elif topic == "limitations":
            allowed = category == topic
        else:
            allowed = topic == "all" or topic == category
        if allowed:
            sources = [_source(root, source) for source in row["sources"]]
            results.append({**row, "sources": sources, "traceable": any(
                source["state"] in {"present", "git_snapshot"} for source in sources)})
    missing = [row["id"] for row in results if not row["traceable"]]
    return {"tool": "research_evidence", "status": "partial" if missing else "ok",
            "topic": topic, "results": results, "sources": {"catalog": {"path": EVIDENCE}},
            "warnings": ["部分研究条目在当前快照缺少来源，相关结果不出现在报告正文。"] if missing else []}


def prediction_status(root, industry, horizon=5):
    registry = read_json(root / MODELS)
    if registry["schema_version"] != 1:
        raise DataError("模型注册表版本无效。")
    matches = [entry for entry in registry["models"] if industry in entry["industries"] and horizon in entry["horizons"]]
    # This release only implements eligibility inspection. Catalog changes cannot start inference.
    reason = "该行业与期限暂无通过前瞻验证且经批准的模型。"
    if any(row["status"] == "approved" for row in matches):
        reason = "当前版本没有经过验收的预测执行入口。"
    return {
        "tool": "prediction_status", "industry": industry, "horizon": horizon, "status": "unavailable",
        "prediction": None, "reason": reason,
        "warnings": ["已登记的历史评估不能作为当前概率。涉及 GUBA 的首次真实可得时间和修订记录仍未核实。"],
        "registered_models": matches,
        "factor_research": [
            "绝对讨论活跃度：事先冻结 log_post_rate；先取得带首次可得时间和修订版本的独立新样本。",
            "市场广度与成交活跃度：在独立时期内固定候选，采用同日配对时间前推，对照纯行情和训练上涨率。",
            "同步登记校准、平衡准确率、覆盖、剔除规则与失败结果。"
        ],
        "sources": {"registry": {"path": MODELS}, "study_directory": {"path": EVIDENCE}},
    }
