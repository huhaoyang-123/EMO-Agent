"""Run the early historical replication with the locked five-day heat diagnostic."""
import argparse
import json
from pathlib import Path
import re

import duckdb
import pandas as pd
from threadpoolctl import threadpool_limits

from emo_agent.company import require_clean, write_json
from emo_agent.dataset import git_revision, sha256
from emo_agent.heat_increment import features, fit_walk_forward, matched_diagnostic, predictive_scores, volume_surprise
from emo_agent.state_paths import classify, windows
from emo_agent.state_returns import CONTROL, STATE, active_grid, outcome_fields, peer_returns, sentiment_features

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"data/derived/heat_early_v1/aligned_cutoff_fixed"
KEYS = ["date","sector","code"]


def market_panel(calendar, membership, prices):
    active = active_grid(membership,calendar)
    prices = prices.assign(price=prices.Adjprcnd.where(prices.Dnshrtrd.gt(0)),
                           daily=prices.Dretnd.where(prices.Dnshrtrd.gt(0) & prices.Dretnd.gt(-1)))
    local = active.merge(prices[["date","code","daily"]],on=["date","code"],how="left",validate="one_to_one")
    stocks = {code:group.set_index("date").reindex(calendar) for code,group in prices.groupby("code")}
    results = {}
    for sector, peers in local.groupby("sector"):
        stats = peers.groupby("date").daily.agg(["sum","count","size"]).reindex(calendar)
        for code,days in peers.groupby("code"):
            if code in stocks:
                stock = stocks[code]
                comparison = peer_returns(stats,days,calendar,.5)
                results[(sector,code)] = (stock.price,stock.daily,comparison,pd.DatetimeIndex(days.date))
    return results


def evaluate(assignments, panel, volume, securities, calendar, folds, baseline, forward):
    items = []
    setup = {"previous":baseline["previous"],"forward":forward,"early":baseline["horizon"]}
    for (sector,code), sample in assignments.groupby(["sector","code"]):
        if (sector,code) not in securities:
            continue
        market,_,reference,_ = securities[(sector,code)]
        w = windows(calendar,pd.DatetimeIndex(sample.date),market,reference,setup)
        items.append(w[["early","raw_-5","raw_-1","raw_0","relative_-5","relative_-1","relative_0"]]
                     .assign(code=code,sector=sector).rename_axis("date").reset_index())
    prepared = assignments.merge(pd.concat(items,ignore_index=True),on=KEYS,validate="one_to_one")
    formed = features(prepared,volume,baseline)
    estimates, counts, strict = matched_diagnostic(formed,assignments,baseline)
    strict = strict.merge(panel[[*KEYS,"relative_20","volatility_20"]].rename(columns={
        "relative_20":"past_relative_20"}),on=KEYS,validate="one_to_one")
    predictions,maturity = fit_walk_forward(strict,folds,calendar,baseline)
    errors = predictive_scores(predictions,baseline)
    period = (prepared.assign(year=prepared.date.dt.year).groupby(["year","sector"])
              .agg(complete_rows=("code","size"), companies=("code","nunique"), dates=("date","nunique")).reset_index())
    return dict(matching=estimates,counts=counts,predictions=predictions,split=maturity,forecast=errors,complete=period)


def conclusion(report, settings):
    estimates = report["matching"]
    fund = estimates[estimates.model.eq("volume_common")]
    item = fund[fund.fold.eq("all") & fund.sector.eq("total")].iloc[0]
    cycle = fund[fund.fold.ne("all") & fund.sector.eq("total")]
    sector = fund[fund.fold.eq("all") & fund.sector.ne("total")]
    original = estimates[estimates.fold.eq("all") & estimates.sector.eq("total") & estimates.model.eq("strict")].iloc[0]
    scores = report["forecast"]
    gain = scores[scores.fold.eq("all") & scores.sector.eq("total") & scores.model.eq("market_heat")].iloc[0]
    checks = dict(
        original_negative=bool(original.adjusted_high<0),
        fully_controlled_negative=bool(item.adjusted_high<0),
        enough_negative_quarters=bool(cycle.difference.lt(0).sum()>=settings["minimum_negative_quarters"]),
        enough_negative_industries=bool(sector.difference.lt(0).sum()>=settings["minimum_negative_industries"]),
        lower_prediction_interval_positive=bool(gain.low>0),
    )
    verdict = ("test_overnight_decomposition" if all(v for k,v in checks.items() if k!="original_negative")
               else "partial_replication" if checks["original_negative"] else "not_replicated")
    return dict(verdict=verdict, checks=checks, old_rule=float(original.difference), full_rule=float(item.difference),
                full_interval=[float(item.adjusted_low),float(item.adjusted_high)],
                mse_increment=float(gain.gain), mse_interval=[float(gain.low),float(gain.high)],
                negative_quarters=int(cycle.difference.lt(0).sum()), tested_quarters=len(cycle),
                negative_sectors=int(sector.difference.lt(0).sum()), tested_sectors=len(sector))


def main(run_id):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+",run_id):
        raise ValueError("Invalid run ID")
    require_clean(ROOT)
    out = ROOT/"outputs"/run_id
    if out.exists():
        raise FileExistsError(out)
    configs = [ROOT/"configs"/(name+".json") for name in
               ("heat_early_v1","heat_increment_v1","sentiment_state_20d_v1")]
    setup,baseline,state = [json.loads(path.read_text(encoding="utf8")) for path in configs]
    manifest_path = BASE/"manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    for name,value in manifest["artifacts"].items():
        if sha256(BASE/name)!=value:
            raise ValueError(f"Aligned input changed: {name}")
    state["prediction_start"] = setup["training_start"]
    calendar = pd.DatetimeIndex(pd.read_csv(BASE/"calendar.csv",parse_dates=["date"]).date,name="date")
    members = pd.read_csv(BASE/"members.csv",dtype={"code":str,"sector":str},parse_dates=["in_date","out_date"])
    with duckdb.connect() as con:
        posts, prices = [con.read_parquet(str(BASE/(name+".parquet"))).df() for name in ("sentiment","prices")]
    if posts.latest.gt(posts.date+pd.Timedelta(hours=16)).any():
        raise ValueError("Post-cutoff observations in early company-day input")
    volume = volume_surprise(prices,calendar,baseline)
    securities = market_panel(calendar,members,prices)
    components = []
    for (sector,code),(price,daily,reference,days) in securities.items():
        fields = outcome_fields(price,daily,reference,setup["state_horizon"])
        components.append(fields.loc[days].assign(code=code,sector=sector).rename_axis("date").reset_index())
    observed = sentiment_features(posts,calendar,state)
    panel = pd.concat(components,ignore_index=True).merge(observed,on=["date","code"],how="left",
                                                         validate="one_to_one")
    panel["available"] = panel[STATE].notna().all(axis=1)
    panel["eligible"] = panel.available & panel[[*CONTROL,"target"]].notna().all(axis=1)
    quarters = pd.period_range(setup["test_start"],setup["test_end"],freq="Q")
    folds = [dict(name=str(q),train_end=str(q.start_time.date()-pd.Timedelta(days=1)),
                  evaluation_end=str(q.end_time.date())) for q in quarters]
    with threadpool_limits(limits=2):
        assignments,_ = classify(panel,folds,state,baseline,calendar)
        main_report = evaluate(assignments,panel,volume,securities,calendar,folds,baseline,setup["state_horizon"])
        shorter_report = evaluate(assignments,panel,volume,securities,calendar,folds,baseline,baseline["horizon"])
    out.mkdir(exist_ok=False)
    for name,report in [("primary",main_report),("short_window",shorter_report)]:
        for table,value in report.items():
            value.to_csv(out/f"{name}_{table}.csv",index=False)
    decisions = {name:conclusion(report,setup) for name,report in
                 [("primary",main_report),("short_window",shorter_report)]}
    write_json(out/"decision.json",decisions)
    write_json(out/"run.json",dict(code_commit=git_revision(ROOT),
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in [*configs,manifest_path]},
        artifacts={p.name:sha256(p) for p in sorted(out.iterdir())}))
    print(json.dumps(decisions),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",required=True)
    main(parser.parse_args().run_id)
