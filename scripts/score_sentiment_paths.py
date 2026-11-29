"""Run the local exploratory event-path study from the accepted data snapshots."""
import argparse
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from emo_agent.company import require_clean, write_json
from emo_agent.dataset import git_revision, sha256
from emo_agent.state_paths import (
    METRICS, aggregate, classify, collect_windows, criteria, matching_table, path_names,
)
from emo_agent.state_returns import STATE, build_panel
from score_sentiment_state_20d import INPUTS, ROOT, read_sources

FROZEN = ROOT / "outputs/sentiment_state_20d_v1"


def profile(rows, group, config):
    records = []
    for (sector,kind), part in rows.groupby(["sector",group], sort=True):
        for column in [*path_names(config,"raw"),*path_names(config,"relative")]:
            family,day = column.rsplit("_",1)
            values = part[column]
            records.append(dict(sector=sector,group=kind,series=family,day=int(day),
                                rows=len(values),dates=part.date.nunique(),assets=part.code.nunique(),
                                mean=float(values.mean()),median=float(values.median()),
                                q25=float(values.quantile(.25)),q75=float(values.quantile(.75))))
    return pd.DataFrame(records)


def chart(name, tables, out, config):
    days = np.arange(-config["previous"],config["forward"]+1)
    fig,axes = plt.subplots(2,3,figsize=(13.6,7.2),sharex=True,layout="constrained")
    row_labels = [("heat", "Heat entry", "Newly hot", "Continued ordinary"),
                  ("tone","Direction within hot states","Newly hot bullish","Newly hot bearish")]
    for i,(key,title,first,second) in enumerate(row_labels):
        table = tables[key]
        for j,(series,caption) in enumerate([("raw","Price path"),("relative","Relative path"),
                                             ("relative","Relative difference")]):
            ax = axes[i,j]
            if not table.empty:
                sample = table[table.fold.eq("all") & table.sector.eq("total")].set_index("outcome")
                curve = sample.loc[path_names(config,series)]
                if j<2:
                    ax.plot(days,100*curve.arm1,label=first,color="#106575")
                    ax.plot(days,100*curve.arm2,label=second,color="#ad522d")
                    ax.legend(loc="best",fontsize=8,frameon=False)
                else:
                    ax.plot(days,100*curve.difference,color="#43327d")
                    ax.fill_between(days,100*curve.low,100*curve.high,color="#43327d",alpha=.15,
                                    label="Pointwise 95% interval")
                    ax.legend(loc="best",fontsize=8,frameon=False)
            ax.axvline(0,color="#475569",lw=1)
            ax.axhline(0,color="#a3aebd",lw=.7)
            ax.axvline(5,color="#a3aebd",lw=.7,ls=":")
            ax.set_title(f"{title} · {caption}",fontsize=10)
            ax.set_ylabel("Cumulative return / difference (%)")
            ax.grid(axis="y",alpha=.18)
            if i==1:
                ax.set_xlabel("Trading days from state entry")
    fig.suptitle(("Company" if name=="company" else "Industry")+
                 " paths around a change in forum activity",fontsize=16,fontweight="bold")
    fig.savefig(out/f"{name}_matched_paths.png",dpi=170)
    plt.close(fig)


def plot_clusters(name, rows, out, config):
    fig, axes = plt.subplots(2,3,figsize=(12.8,6.4),sharex=True,sharey=True,layout="constrained")
    days = np.arange(-config["previous"],config["forward"]+1)
    for label,ax in enumerate(axes.flat):
        values = rows.loc[rows.cluster.eq(label),path_names(config,"relative")]
        if len(values):
            ax.fill_between(days,100*values.quantile(.25),100*values.quantile(.75),
                            color="#176b76",alpha=.20)
            ax.plot(days,100*values.median(),color="#176b76")
        ax.axvline(0,color="#475569",lw=1)
        ax.axhline(0,color="#a3aebd",lw=.7)
        ax.set_title(f"Cluster {label+1} · {len(values):,} entries")
        ax.set_xlabel("Trading days from state entry")
        ax.set_ylabel("Relative return (%)")
    fig.suptitle(("Company" if name=="company" else "Industry")+
                 " K-means cluster entries · median and middle 50%",fontsize=15,fontweight="bold")
    fig.savefig(out/f"{name}_cluster_paths.png",dpi=170)
    plt.close(fig)


def main(run_id):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+",run_id):
        raise ValueError("Invalid run ID")
    require_clean(ROOT)
    out = ROOT/"outputs"/run_id
    if out.exists():
        raise FileExistsError(out)
    snapshot = FROZEN/"run.json"
    prior_run = json.loads(snapshot.read_text(encoding="utf8"))
    paths = {name: ROOT/value for name,value in INPUTS.items()}
    path_config = ROOT/"configs/sentiment_path_v1.json"
    inputs = [snapshot,path_config,*paths.values()]
    for key in INPUTS.values():
        if sha256(ROOT/key)!=prior_run["inputs"][key]:
            raise ValueError(f"Source changed since 20-day study: {key}")
    state = json.loads(paths["config"].read_text(encoding="utf8"))
    config = json.loads(path_config.read_text(encoding="utf8"))
    folds = json.loads(paths["folds"].read_text(encoding="utf8"))["folds"]
    clock, sources = read_sources(state,paths)
    assignments, centers = {}, {}
    with threadpool_limits(limits=2):
        for name in ["company","industry"]:
            source = FROZEN/f"{name}_panel.csv"
            if sha256(source)!=prior_run["artifacts"][source.name]:
                raise ValueError(f"Original panel hash changed: {name}")
            inputs.append(source)
            panel = pd.read_csv(source,dtype={"code":str,"sector":str},parse_dates=["date","label_end"])
            assignments[name],centers[name] = classify(panel,folds,state,config,clock)
    callback,pieces = collect_windows(assignments,clock,config)
    build_panel(clock,*sources,state,collect_paths=callback)
    keys = ["date","sector","code"]
    columns = [*path_names(config,"raw"),*path_names(config,"relative"),*METRICS]
    out.mkdir(exist_ok=False)
    decisions = {}
    with threadpool_limits(limits=2):
        for name,frame in assignments.items():
            actual = pd.concat(pieces[name],ignore_index=True)
            events = frame.merge(actual,on=keys,how="left",validate="one_to_one")
            events["complete"] = events["raw_0"].notna()
            complete = events[events.complete]
            events[[*frame.columns,"complete"]].to_csv(out/f"{name}_coverage.csv",index=False)
            complete.to_csv(out/f"{name}_complete_paths.csv",index=False)
            tables,summary = {},{}
            for comp in ["heat","tone"]:
                subset,daily,strata,arms = matching_table(complete,comp,name=="company",columns)
                result = aggregate(daily,strata,arms,frame,config,name=="company",columns)
                result.to_csv(out/f"{name}_{comp}_contrast.csv",index=False)
                if len(subset):
                    profile(subset,"arm",config).to_csv(out/f"{name}_{comp}_distribution.csv",index=False)
                summary[comp] = dict(matched_rows=len(subset), dates=subset.date.nunique(),
                                     by_arm=subset.arm.value_counts().to_dict(), tests=criteria(result,config))
                tables[comp] = result
            entries = complete.loc[complete.cluster_entry]
            fixed = complete.loc[complete.entry]
            profile(fixed,"state",config).to_csv(out/f"{name}_state_profiles.csv",index=False)
            profile(entries,"cluster",config).to_csv(out/f"{name}_cluster_profiles.csv",index=False)
            pd.DataFrame(centers[name],columns=STATE).rename_axis("cluster").to_csv(out/f"{name}_cluster_centers.csv")
            chart(name,tables,out,config)
            plot_clusters(name,entries,out,config)
            decisions[name] = dict(classified=len(frame), complete=len(complete), fixed_entries=len(fixed),
                                   cluster_entries=len(entries), **summary)
            print(name,decisions[name],flush=True)
    write_json(out/"decision.json",decisions)
    write_json(out/"run.json",dict(code_commit=git_revision(ROOT),
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in inputs},
        artifacts={p.name:sha256(p) for p in sorted(out.iterdir())}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",required=True)
    main(parser.parse_args().run_id)
