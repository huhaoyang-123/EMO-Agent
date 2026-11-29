"""Run the frozen cross-industry study using locally verified input snapshots."""
import argparse
import json
from pathlib import Path
import re

import duckdb
import pandas as pd
from threadpoolctl import threadpool_limits

from emo_agent.company import ARMS, require_clean, write_json
from emo_agent.cross_score import KEYS, MODELS, fit_folds, summaries, validate_predictions, verdict
from emo_agent.dataset import git_revision, sha256

ROOT = Path(__file__).resolve().parents[1]


def verified_panel(config):
    dataset = ROOT / config["dataset"]
    verification = dataset / "verification.json"
    audit = json.loads(verification.read_text(encoding="utf-8"))
    if not audit["passed"]:
        raise ValueError("Cross-industry dataset has not passed acceptance")
    paths = [dataset / f"{name}.parquet" for name in ("company_days", "split_membership")]
    for path in paths:
        if sha256(path) != audit["sha256"][path.relative_to(ROOT).as_posix()]:
            raise ValueError(f"Verified input hash changed: {path.name}")
    with duckdb.connect() as con:
        panel, membership = [con.read_parquet(str(path)).df() for path in paths]
    if set(panel.sector) != set(config["sectors"]):
        raise ValueError("Unexpected historical industry universe")
    panel["eligible"] = panel.market_eligible
    panel["slot_coverage"] = panel.observed_slots / panel.expected_slots
    panel["hour_coverage"] = panel.observed_hours / panel.expected_hours
    panel["window_hours"] = (panel.cutoff_shanghai - panel.window_start).dt.total_seconds() / 3600
    for source, target in [("net_sentiment", "sentiment_missing"),
                           ("post_heat_20", "heat_history_missing"),
                           ("sentiment_change_5", "direction_history_missing")]:
        panel[target] = panel[source].isna().astype(int)
    if panel.duplicated(["code", "date"]).any():
        raise ValueError("Panel company/date duplicated")
    return panel.sort_values(["date", "code"]), membership, [verification, *paths]


def optical_predictions(config):
    root = ROOT / config["optical_run"]
    path = root / "predictions.csv"
    manifest = root / "run.json"
    history = json.loads(manifest.read_text(encoding="utf-8"))
    if history["artifacts"][path.name] != sha256(path):
        raise ValueError("Original optical prediction hash changed")
    raw = pd.read_csv(path, dtype={"code": str})
    raw = raw[raw.universe.eq("company")].assign(sector="optical")
    table = raw.pivot(index=[*KEYS, "actual"], columns="model", values="probability_up")
    table = table.rename(columns=dict(zip(ARMS, MODELS[1:], strict=True))).reset_index().rename_axis(columns=None)
    validate_predictions(table)
    return table.assign(attention_band="optical"), [manifest, path]


def main(run_id):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", run_id):
        raise ValueError("Invalid run ID")
    require_clean(ROOT)
    out = ROOT / "outputs" / run_id
    if out.exists():
        raise FileExistsError(out)
    config_path = ROOT / "configs/cross_industry_score_v1.json"
    folds_path = ROOT / "configs/company_pilot_v1.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    folds = json.loads(folds_path.read_text(encoding="utf-8"))["folds"]
    panel, registered, inputs = verified_panel(config)
    optical, optical_inputs = optical_predictions(config)
    with threadpool_limits(limits=2):
        predictions, coefficients = fit_folds(panel, registered, config, folds)
    scores = summaries(pd.concat([predictions, optical], ignore_index=True), config)
    decision = verdict(scores, config)
    out.mkdir(exist_ok=False)
    predictions.to_csv(out / "predictions.csv", index=False)
    coefficients.to_csv(out / "coefficients.csv", index=False)
    scores.to_csv(out / "scores.csv", index=False)
    write_json(out / "decision.json", decision)
    files = [config_path, folds_path, *inputs, *optical_inputs]
    write_json(out / "run.json", {
        "run_id": run_id, "code_commit": git_revision(ROOT), "assessment": "retrospective_development_only",
        "rows": len(predictions), "models": len(config["horizons"]) * len(folds) * len(ARMS),
        "inputs": {p.relative_to(ROOT).as_posix(): sha256(p) for p in files},
        "artifacts": {p.name: sha256(p) for p in sorted(out.iterdir())},
    })
    print(json.dumps(decision, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    main(parser.parse_args().run_id)
