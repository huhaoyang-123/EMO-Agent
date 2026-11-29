"""Reproduce and diagnose five-day relative weakness after a GUBA heat entry."""
import argparse
import json
from pathlib import Path
import re

import pandas as pd
from threadpoolctl import threadpool_limits

from emo_agent.company import require_clean, write_json
from emo_agent.dataset import git_revision, sha256
from emo_agent.heat_increment import (
    features, fit_walk_forward, matched_diagnostic, predictive_scores, volume_surprise,
)
from emo_agent.state_paths import collect_windows
from emo_agent.state_returns import build_panel
from score_sentiment_state_20d import INPUTS, ROOT, read_sources

PATH_RUN = ROOT/"outputs/sentiment_path_v1"
PANEL_RUN = ROOT/"outputs/sentiment_state_20d_v1"
EARLIER = ROOT/"outputs/cross_industry_score_v1"
KEYS = ["date","sector","code"]


def load_frozen_file(folder, file):
    manifest = json.loads((folder/"run.json").read_text(encoding="utf8"))
    path = folder/file
    if sha256(path)!=manifest["artifacts"][file]:
        raise ValueError(f"Input hash changed: {path}")
    return path


def run_tail(coverage, clock, sources, state, config):
    tail = coverage[coverage.date.between(config["tail_from"],config["tail_through"])]
    path_config = dict(previous=config["previous"],forward=config["horizon"],early=config["horizon"])
    callback,pieces = collect_windows({"company":tail,"industry":tail.iloc[:0]},clock,path_config)
    build_panel(clock,*sources,state,collect_paths=callback)
    windows = pd.concat(pieces["company"],ignore_index=True)
    return tail.merge(windows,on=KEYS,validate="one_to_one")


def outcome(summary, scores, config):
    differences = summary[summary.fold.eq("all") & summary.sector.eq("total")].set_index("model")
    strict = float(differences.loc["strict","difference"])
    common = float(differences.loc["strict_common","difference"])
    controlled = differences.loc["volume_common"]
    additional = scores[scores.fold.eq("all") & scores.sector.eq("total") &
                        scores.model.eq("market_heat")].iloc[0]
    attenuation = float(1-abs(controlled.difference)/abs(common)) if common else None
    interval_crosses = bool(controlled.adjusted_low<=0<=controlled.adjusted_high)
    if attenuation is not None and attenuation>config["attenuation_fraction"] and interval_crosses and additional.low<=0:
        interpretation = "consistent_with_recent_market_shock_marker"
    elif controlled.adjusted_high<0 and additional.low>0:
        interpretation = "historical_increment_candidate"
    else:
        interpretation = "insufficient_to_separate_explanations"
    return dict(interpretation=interpretation, independent_replication="unavailable",
                strict_difference=strict, common_difference=common,
                controlled_difference=float(controlled.difference),
                adjusted_interval=[float(controlled.adjusted_low),float(controlled.adjusted_high)],
                attenuation=attenuation, historical_heat_mse_gain=float(additional.gain),
                heat_mse_interval=[float(additional.low),float(additional.high)])


def main(run_id):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+",run_id):
        raise ValueError("Invalid run ID")
    require_clean(ROOT)
    out = ROOT/"outputs"/run_id
    if out.exists():
        raise FileExistsError(out)
    paths = {name:ROOT/value for name,value in INPUTS.items()}
    config_file = ROOT/"configs/heat_increment_v1.json"
    config = json.loads(config_file.read_text(encoding="utf8"))
    state = json.loads(paths["config"].read_text(encoding="utf8"))
    folds = json.loads(paths["folds"].read_text(encoding="utf8"))["folds"]
    input_files = [config_file,*paths.values()]
    for folder,file in [(PATH_RUN,"company_complete_paths.csv"),(PATH_RUN,"company_coverage.csv"),
                        (PANEL_RUN,"company_panel.csv"),(EARLIER,"predictions.csv")]:
        input_files.extend([folder/"run.json",load_frozen_file(folder,file)])
    clock, sources = read_sources(state,paths)
    prices = sources[2]
    volume = volume_surprise(prices,clock,config)
    controls = pd.read_csv(PANEL_RUN/"company_panel.csv",usecols=[*KEYS,"relative_20","volatility_20"],
                           dtype={"code":str,"sector":str},parse_dates=["date"])
    controls = controls.rename(columns={"relative_20":"past_relative_20"})
    data = pd.read_csv(PATH_RUN/"company_complete_paths.csv",dtype={"code":str,"sector":str},parse_dates=["date"])
    coverage = pd.read_csv(PATH_RUN/"company_coverage.csv",dtype={"code":str,"sector":str},parse_dates=["date"])
    frame = features(data,volume,config)
    with threadpool_limits(limits=2):
        summary,units,strict = matched_diagnostic(frame,coverage,config)
        strict = strict.merge(controls,on=KEYS,validate="one_to_one")
        predictions,split = fit_walk_forward(strict,folds,clock,config)
        scores = predictive_scores(predictions,config)
        decision = outcome(summary,scores,config)
    tail = run_tail(coverage,clock,sources,state,config)
    tail_summary,tail_units,tail_strict = matched_diagnostic(features(tail,volume,config),coverage,config,resample=False)
    earlier = pd.read_csv(EARLIER/"predictions.csv",dtype={"code":str,"sector":str},parse_dates=["date"],
                          usecols=[*KEYS,"horizon"])
    overlap = tail_strict[KEYS].merge(earlier.loc[earlier.horizon.eq(5),KEYS],on=KEYS,validate="one_to_one")
    decision["tail"] = dict(available_rows=len(tail),matched_rows=len(tail_strict),
                            matched_dates=tail_strict.date.nunique(),overlap_earlier_5d_rows=len(overlap))
    out.mkdir(exist_ok=False)
    tables = dict(matching=summary,coverage=units,predictions=predictions,split=split,forecast=scores,
                  tail_matching=tail_summary,tail_coverage=tail_units)
    for key,table in tables.items():
        table.to_csv(out/f"{key}.csv",index=False)
    write_json(out/"decision.json",decision)
    write_json(out/"run.json",dict(code_commit=git_revision(ROOT),
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in input_files},
        artifacts={p.name:sha256(p) for p in sorted(out.iterdir())}))
    print(json.dumps(decision),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",required=True)
    main(parser.parse_args().run_id)
