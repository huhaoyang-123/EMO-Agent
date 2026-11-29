"""Run the frozen local 20-day sentiment state experiment."""
import argparse
import json
from pathlib import Path
import re

import duckdb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from emo_agent.company import require_clean, write_json
from emo_agent.dataset import git_revision, sha256
from emo_agent.state_experiment import core_contrast, decisions, experiment, profiles, score
from emo_agent.state_returns import STATES, build_panel

ROOT = Path(__file__).resolve().parents[1]
CROSS = "data/derived/cross_industry_v1"
INPUTS = {
    "config": "configs/sentiment_state_20d_v1.json",
    "folds": "configs/company_pilot_v1.json",
    "calendar": "data/input/market/trading_calendar.csv",
    "members": f"{CROSS}/industry_intervals.csv",
    "sentiment": f"{CROSS}/sentiment_panel.parquet",
    "prices": f"{CROSS}/aligned/selected_prices.parquet",
    "audit": f"{CROSS}/aligned/verification.json",
    "optical_members": "data/input/market/index_931723_members.csv",
    "optical_sentiment": "data/derived/company_pilot_v1/company_samples.csv",
    "optical_metadata": "data/derived/company_pilot_v1/metadata.json",
    "optical_close": "data/input/market/index_931723_full.csv",
    "market_close": "data/input/context/market_index_000985.csv",
}


def read_sources(config, paths):
    verification = json.loads(paths["audit"].read_text(encoding="utf8"))
    if not verification["passed"]:
        raise ValueError("Cross-industry data acceptance required")
    for name in ("sentiment", "prices"):
        if sha256(paths[name]) != verification["sha256"][INPUTS[name]]:
            raise ValueError(f"Input hash changed: {name}")
    optical_metadata = json.loads(paths["optical_metadata"].read_text(encoding="utf8"))
    if sha256(paths["optical_sentiment"]) != optical_metadata["outputs"][paths["optical_sentiment"].name]:
        raise ValueError("Original optical sentiment hash changed")
    calendar = pd.read_csv(paths["calendar"], parse_dates=["date"]).date
    calendar = pd.DatetimeIndex(
        calendar[calendar.between("2023-10-31", config["label_date_limit"])], name="date"
    )
    if not calendar.is_unique or not calendar.is_monotonic_increasing:
        raise ValueError("Invalid market calendar")
    members = pd.read_csv(paths["members"], dtype={"code":str,"sector":str}, parse_dates=["in_date","out_date"])
    members = members[members.sector.isin(set(config["industries"])-{"931723"})]
    optical_members = pd.read_csv(paths["optical_members"], dtype={"stkcd":str}, parse_dates=["in_date","out_date"])
    optical_members = optical_members.rename(columns={"stkcd":"code"}).assign(sector="931723")
    with duckdb.connect() as con:
        sentiment = con.read_parquet(str(paths["sentiment"])).df().rename(
            columns={"day":"date","total_posts":"posts","observed_hours":"hours"})
        prices = con.read_parquet(str(paths["prices"])).df().rename(columns={"Stkcd":"code","Trddt":"date"})
    sentiment["date"] = pd.to_datetime(sentiment.date)
    prices["date"] = pd.to_datetime(prices.date)
    # Match the frozen universe of symbols whose return source was requested.
    members = members[members.code.isin(prices.code.unique())]
    if sentiment.latest_interval.gt(sentiment.cutoff_shanghai).any():
        raise ValueError("Sentiment after cutoff")
    optical_sentiment = pd.read_csv(paths["optical_sentiment"], dtype={"code":str}, parse_dates=["date"],
        usecols=["code","date","Tpostnum","Pospostnum","Negpostnum","observed_hours","expected_hours"])
    optical_sentiment = optical_sentiment.rename(columns={"Tpostnum":"posts","Pospostnum":"pos","Negpostnum":"neg",
                                                         "observed_hours":"hours"})
    for frame in (sentiment, prices, optical_sentiment):
        if frame.duplicated(["code","date"]).any() or not frame.code.str.fullmatch(r"\d{6}").all():
            raise ValueError("Invalid company input keys")
    for frame in (sentiment,optical_sentiment):
        observed = frame.loc[frame.hours.gt(0)]
        if observed[["posts","pos","neg"]].isna().any().any() or (
            observed.pos+observed.neg > observed.posts
        ).any():
            raise ValueError("Invalid observed sentiment counts")
    optical_close = pd.read_csv(paths["optical_close"], parse_dates=["date"]).set_index("date")
    market_close = pd.read_csv(paths["market_close"], parse_dates=["date"]).set_index("date").close
    return calendar, (members,sentiment,prices,optical_members,optical_sentiment,
                      optical_close.loc[optical_close.source.eq("csindex_official"),"close"],market_close)


def main(run_id):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", run_id):
        raise ValueError("Invalid run ID")
    require_clean(ROOT)
    out = ROOT / "outputs" / run_id
    if out.exists():
        raise FileExistsError(out)
    paths = {name:ROOT/value for name,value in INPUTS.items()}
    config = json.loads(paths["config"].read_text(encoding="utf8"))
    folds = json.loads(paths["folds"].read_text(encoding="utf8"))["folds"]
    calendar, inputs = read_sources(config, paths)
    company, industry = build_panel(calendar, *inputs, config)
    out.mkdir(exist_ok=False)
    results = {}
    for name, panel in [("company",company), ("industry",industry)]:
        if not np.isfinite(panel.loc[panel.eligible,"target"]).all():
            raise ValueError("Nonfinite outcome")
        with threadpool_limits(limits=2):
            predictions, holdout, folds_audit = experiment(panel, folds, config)
        scores = score(predictions, config)
        core = core_contrast(holdout, config, company=name=="company")
        description = profiles(holdout, STATES, calendar)
        availability = holdout.groupby(["fold","sector"]).agg(
            rows=("code","size"), classified=("state","count"), evaluated=("eligible","sum"))
        clusters = predictions.groupby(["fold","sector","cluster"]).target.agg(["count","mean","median"])
        decision = decisions(scores, core, config)
        for key, table in dict(panel=panel, predictions=predictions, scores=scores, core=core,
                               profiles=description, holdout=holdout).items():
            table.to_csv(out/f"{name}_{key}.csv",index=False)
        for key, table in dict(coverage=availability,clusters=clusters).items():
            table.to_csv(out/f"{name}_{key}.csv")
        write_json(out/f"{name}_folds.json",folds_audit)
        results[name] = dict(rows=len(predictions), dates=predictions.date.nunique(),
                             assets=predictions.code.nunique(), last_date=str(predictions.date.max().date()), **decision)
        print(name, results[name], flush=True)
    write_json(out/"decision.json",results)
    write_json(out/"run.json",dict(code_commit=git_revision(ROOT),inputs={
        INPUTS[k]:sha256(v) for k,v in paths.items()}, artifacts={p.name:sha256(p) for p in sorted(out.iterdir())}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",required=True)
    main(parser.parse_args().run_id)
