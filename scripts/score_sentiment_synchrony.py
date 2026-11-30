"""Freeze outcome-blind synchrony events, then test paired price paths locally."""
import argparse
import json
from pathlib import Path
import re

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from emo_agent.company import require_clean, write_json
from emo_agent.dataset import git_revision, sha256
from emo_agent.state_paths import windows
from emo_agent.state_returns import active_grid, sentiment_features
from emo_agent.synchrony import SYNC, catalogue, curves, pair_events, pair_paths, verdict

ROOT = Path(__file__).resolve().parents[1]
EARLY = ROOT/"data/derived/heat_early_v1/aligned_cutoff_fixed"
LATE = ROOT/"data/derived/cross_industry_v1"
MARKET = ROOT/"data/input"
COMPANY = ROOT/"data/derived/company_pilot_v1"
SETTINGS = ROOT/"configs/sentiment_synchrony_v1.json"
STATE_SETTINGS = ROOT/"configs/sentiment_state_20d_v1.json"


def signed_input(path, manifest, key, field):
    checks = json.loads(manifest.read_text(encoding="utf8"))
    if sha256(path)!=checks[field][key]:
        raise ValueError(f"Input hash changed: {path.name}")
    return path


def early_input(name):
    return signed_input(EARLY/name,EARLY/"manifest.json",name,"artifacts")


def event_inputs():
    early = early_input("sentiment.parquet")
    late = LATE/"sentiment_panel.parquet"
    signed_input(late,LATE/"aligned/verification.json",late.relative_to(ROOT).as_posix(),"sha256")
    optical = signed_input(COMPANY/"company_samples.csv",COMPANY/"metadata.json","company_samples.csv","outputs")
    return [early,late,optical]


def clocks():
    index = pd.read_csv(early_input("calendar.csv"),parse_dates=["date"]).date
    early = pd.DatetimeIndex(index,name="date")
    index = pd.read_csv(MARKET/"market/trading_calendar.csv",parse_dates=["date"]).date
    late = pd.DatetimeIndex(index[index.between("2023-10-31","2026-07-07")],name="date")
    return {"early":early,"late":late}


def make_catalogue(out, config):
    paths = event_inputs()
    with duckdb.connect() as con:
        early = con.read_parquet(str(paths[0])).df()
        late = con.read_parquet(str(paths[1])).df().rename(columns={
            "day":"date","total_posts":"posts","observed_hours":"hours","latest_interval":"latest"})
    optical = pd.read_csv(paths[2],dtype={"code":str},parse_dates=["date"],
                         usecols=["date","code","member_at_cutoff","Tpostnum","Pospostnum","Negpostnum",
                                  "observed_hours","expected_hours"])
    optical = optical.loc[optical.member_at_cutoff].assign(sector="931723").rename(columns={
        "Tpostnum":"posts","Pospostnum":"pos","Negpostnum":"neg","observed_hours":"hours"})
    late = pd.concat([late,optical[["date","code","sector","posts","pos","neg","hours","expected_hours"]]],
                     ignore_index=True)
    state = json.loads(STATE_SETTINGS.read_text(encoding="utf8"))
    all_days, summaries, contributors, calibration = [],[],[],[]
    calendars = clocks()
    for name,frame in [("early",early),("late",late)]:
        bad = frame.latest.gt(frame.date+pd.Timedelta(hours=16))
        if bad.any() or frame.duplicated(["date","sector","code"]).any():
            raise ValueError("Duplicate or post-cutoff sentiment")
        clock = calendars[name]
        slices = []
        # A company's lookback uses its own observed history within the same research universe.
        for _,part in frame.groupby("sector",sort=True):
            history = sentiment_features(part,clock,state,include_post_rates=True)
            slices.append(part[["date","code","sector"]].merge(history,on=["date","code"],validate="one_to_one"))
        features = pd.concat(slices,ignore_index=True)
        begin,end = config["score_periods"][name]
        days,contributors_frame,rules = catalogue(features,clock,begin,end,config)
        all_days.append(days.assign(vintage=name))
        contributors.append(contributors_frame.assign(vintage=name))
        calibration.append(rules.assign(vintage=name))
        print(name,len(days),days[days.entry].state.value_counts().to_dict(),flush=True)
    days = pd.concat(all_days,ignore_index=True)
    events = days[days.entry & days.state.isin([*SYNC,"mixed"])]
    summaries = (days.groupby(["vintage","sector"]).agg(trading_days=("state","size"),
        qualifies=("state",lambda s:s.ne("uncertain").sum()),
        broad=("state",lambda s:s.isin([*SYNC,"mixed","broad_unspecified"]).sum()),
        sync_days=("state",lambda s:s.isin(SYNC).sum())).reset_index())
    counts = events.groupby(["vintage","sector","state"]).agg(
        entries=("entry","size"),retained=("retained","sum"),mean_top_share=("top_share","mean")).reset_index()
    pd.concat(contributors,ignore_index=True).to_csv(out/"contributors.csv",index=False)
    pd.concat(calibration,ignore_index=True).to_csv(out/"calibration.csv",index=False)
    summaries.to_csv(out/"frequency.csv",index=False)
    counts.to_csv(out/"episode_counts.csv",index=False)
    days.to_csv(out/"state_days.csv",index=False)
    events.to_csv(out/"events.csv",index=False)
    inputs = paths+[SETTINGS,STATE_SETTINGS,EARLY/"calendar.csv",MARKET/"market/trading_calendar.csv",
                    EARLY/"manifest.json",LATE/"aligned/verification.json",COMPANY/"metadata.json"]
    write_json(out/"catalogue.json",dict(code_commit=git_revision(ROOT),measurement="no_price_values_read",
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in inputs},
        artifacts={p.name:sha256(p) for p in sorted(out.glob("*.csv"))}))


def industry_returns(name, clock):
    if name=="early":
        source = early_input("prices.parquet")
        members = early_input("members.csv")
    else:
        source = LATE/"aligned/selected_prices.parquet"
        signed_input(source,LATE/"aligned/verification.json",source.relative_to(ROOT).as_posix(),"sha256")
        members = LATE/"industry_intervals.csv"
    with duckdb.connect() as con:
        prices = con.read_parquet(str(source)).df()
    prices = prices.rename(columns={"Stkcd":"code","Trddt":"date"})
    prices.date = pd.to_datetime(prices.date)
    prices["daily"] = prices.Dretnd.where(prices.Dnshrtrd.gt(0) & prices.Dretnd.gt(-1))
    membership = pd.read_csv(members,dtype={"code":str,"sector":str},parse_dates=["in_date","out_date"])
    membership = membership[membership.sector.isin(["280000","330000","480000"])]
    grid = active_grid(membership,clock)
    if name=="late":
        optical_members = pd.read_csv(MARKET/"market/index_931723_members.csv",
                dtype={"stkcd":str},parse_dates=["in_date","out_date"]).rename(columns={"stkcd":"code"})
        excluded = active_grid(optical_members.assign(sector="931723"),clock)[["date","code"]]
        grid = grid.merge(excluded,on=["date","code"],how="left",indicator=True)
        grid = grid.loc[grid._merge.eq("left_only"),["date","code","sector"]]
    daily = grid.merge(prices[["date","code","daily"]],how="left",validate="one_to_one").groupby(
        ["date","sector"]).daily.agg(["count","size","mean"])
    values = daily["mean"].where(daily["count"].ge(.5*daily["size"])).unstack().reindex(clock)
    return values,[source,members]


def price_paths(events, config):
    pieces,inputs = [],[]
    for name,clock in clocks().items():
        daily,sources = industry_returns(name,clock)
        inputs.extend(sources)
        for sector in daily:
            actual = daily[sector]
            benchmark = daily.drop(columns=sector).mean(axis=1,skipna=False)
            rows = events[events.vintage.eq(name) & events.sector.eq(sector)]
            pieces.append(join_paths(rows,clock,(1+actual).cumprod().where(actual.notna()),actual,benchmark,config))
        if name=="late":
            optfile = MARKET/"market/index_931723_full.csv"
            mktfile = MARKET/"context/market_index_000985.csv"
            opt = pd.read_csv(optfile,parse_dates=["date"]).set_index("date")
            close = opt.loc[opt.source.eq("csindex_official"),"close"].reindex(clock)
            market = pd.read_csv(mktfile,parse_dates=["date"]).set_index("date").close.reindex(clock)
            actual = close.pct_change(fill_method=None)
            rows = events[events.vintage.eq(name) & events.sector.eq("931723")]
            pieces.append(join_paths(rows,clock,close,actual,market.pct_change(fill_method=None),config))
            inputs.extend([optfile,mktfile,MARKET/"market/index_931723_members.csv"])
    return pd.concat(pieces,ignore_index=True).sort_values(["vintage","date","sector"]).reset_index(drop=True),inputs


def join_paths(rows, clock, price, daily, benchmark, config):
    config = {**config,"early":config["main_horizon"]}
    result = windows(clock,pd.DatetimeIndex(rows.date),price,benchmark,config,daily)
    result.index.name = "date"
    result = result.reset_index()
    before = config["previous"]
    anchor = 1+result[f"raw_{-before}"]
    reference = anchor-result[f"relative_{-before}"]
    result["past_relative"] = 1/anchor-1/reference
    result["past_benchmark"] = 1/reference-1
    result["volatility"] = result.date.map(daily.rolling(20).std())
    result["halfyear"] = result.date.dt.year.astype(str)+"H"+(1+(result.date.dt.month>6).astype(int)).astype(str)
    return rows.merge(result,on="date",validate="one_to_one").dropna(
        subset=["past_relative","past_benchmark","volatility"])


def chart(tables, output):
    fig,axes = plt.subplots(1,2,figsize=(11,4.1),layout="constrained")
    for ax,series in zip(axes,["raw","relative"],strict=True):
        selected = tables[tables.vintage.eq("all") & tables.series.eq(series)]
        if not selected.empty:
            ax.plot(selected.day,100*selected.sync,label="Synchronized",color="#176c75")
            ax.plot(selected.day,100*selected.control,label="Broad heat, mixed direction",color="#bb5d33")
            ax.legend(frameon=False,fontsize=9)
        ax.axvline(0,color="#475569",lw=.8)
        ax.axhline(0,color="#9aa4b2",lw=.8)
        ax.set_title("Raw return" if series=="raw" else "Return relative to peer industries")
        ax.set_xlabel("Trading days since forum event")
        ax.set_ylabel("Directional cumulative return (%)")
        ax.grid(axis="y",alpha=.2)
    fig.suptitle("Matched sector sentiment episodes",fontweight="bold")
    fig.savefig(output,dpi=170)
    plt.close(fig)


def chart_cases(paths, config, output):
    episodes = paths[paths.state.isin(SYNC)]
    if episodes.empty:
        return
    days = list(range(-config["previous"],config["forward"]+1))
    fig,axes = plt.subplots(1,2,figsize=(10.8,4.1),layout="constrained")
    for ax,series in zip(axes,["raw","relative"],strict=True):
        values = episodes[[f"{series}_{d}" for d in days]].to_numpy(dtype=float)
        for i,(sector,date) in enumerate(episodes[["sector","date"]].itertuples(index=False,name=None)):
            ax.plot(days,100*values[i],label=f"{sector} · {date:%Y-%m-%d}")
        ax.axvline(0,color="#475569",lw=.8)
        ax.axhline(0,color="#9aa4b2",lw=.8)
        ax.set_xlabel("Trading days since synchronized forum state")
        ax.set_ylabel("Cumulative return (%)")
        ax.set_title("Raw return" if series=="raw" else "Return relative to peer industries")
        ax.grid(axis="y",alpha=.2)
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle("Observed synchrony episodes · historical cases",fontweight="bold")
    fig.savefig(output,dpi=170)
    plt.close(fig)


def score(out, config):
    manifest = json.loads((out/"catalogue.json").read_text(encoding="utf8"))
    for base,checks in [(ROOT,manifest["inputs"]),(out,manifest["artifacts"])]:
        for file,value in checks.items():
            if sha256(base/file)!=value:
                raise ValueError(f"Catalogue or input changed: {file}")
    events = pd.read_csv(out/"events.csv",dtype={"sector":str},parse_dates=["date"])
    paths,inputs = price_paths(events,config)
    paths.to_csv(out/"price_paths.csv",index=False)
    chart_cases(paths,config,out/"synchrony_case_paths.png")
    coverage = paths.groupby(["vintage","sector","state"]).size().rename("with_complete_path").reset_index()
    events.groupby(["vintage","sector","state"]).size().rename("detected").reset_index().merge(
        coverage,on=["vintage","sector","state"],how="left").fillna(0).to_csv(out/"path_coverage.csv",index=False)
    details = {}
    audit_rows = []
    for label,pool in [("primary",paths[paths.sector.ne("931723")]),("optical",paths[paths.sector.eq("931723")])]:
        pairs = pair_events(pool,config,audit=audit_rows)
        pairs.to_csv(out/f"{label}_pairs.csv",index=False)
        # Freeze the same matches for the deterministic leave-top-three diagnostic.
        parts = {"all":pairs,"retained":pairs.loc[pairs.retained.astype(bool)]}
        details[label] = {}
        for mode,subset in parts.items():
            if subset.empty:
                details[label][mode] = dict(pairs=0,verdict="insufficient_matched_episodes")
                continue
            paths_delta = pair_paths(paths,subset,config)
            estimates = curves(paths_delta,config)
            estimates.to_csv(out/f"{label}_{mode}_curves.csv",index=False)
            paths_delta.to_csv(out/f"{label}_{mode}_paired_paths.csv",index=False)
            details[label][mode] = dict(pairs=len(subset),sectors=subset.sector.nunique(),
                halfyears=subset.halfyear.nunique(),vintages=subset.vintage.value_counts().to_dict(),
                verdict=verdict(subset,estimates,config))
            if label=="primary" and mode=="all":
                chart(estimates,out/"primary_matched_paths.png")
    pd.DataFrame(audit_rows,columns=["vintage","sector","date","same_halfyear","date_gap","matched_heat",
                                    "matched_relative","matched_benchmark","matched_volatility"]).to_csv(
                                        out/"matching_feasibility.csv",index=False)
    write_json(out/"decision.json",details)
    write_json(out/"run.json",dict(code_commit=git_revision(ROOT),
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in inputs},
        artifacts={p.name:sha256(p) for p in sorted(out.iterdir()) if p.name!="run.json"}))
    print(json.dumps(details),flush=True)


def main(stage, run_id):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+",run_id):
        raise ValueError("Invalid run ID")
    require_clean(ROOT)
    out = ROOT/"outputs"/run_id
    config = json.loads(SETTINGS.read_text(encoding="utf8"))
    if stage=="catalogue":
        out.mkdir(exist_ok=False)
        make_catalogue(out,config)
    else:
        score(out,config)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["catalogue","score"])
    parser.add_argument("--run-id",required=True)
    args = parser.parse_args()
    main(args.stage,args.run_id)
