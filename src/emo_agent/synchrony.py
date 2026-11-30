"""Outcome-blind sector-wide forum states and pre-specified event matching."""
import numpy as np
import pandas as pd

from emo_agent.state_returns import STATE

SYNC = ["bullish_sync","bearish_sync"]


def describe_day(rows, expected, config):
    n = len(rows)
    hot = int(rows.hot.sum())
    bullish = int(rows.bullish.sum())
    bearish = int(rows.bearish.sum())
    qualified = n>=config["minimum_company_observations"] and n/expected>=config["minimum_company_coverage"]
    state = "uncertain" if not qualified else "ordinary"
    if qualified and hot/n>=config["broad_heat_share"]:
        state = "broad_unspecified"
        for direction,count in [("bullish",bullish),("bearish",bearish)]:
            if count/hot>=config["aligned_share_among_hot"] and count/n>=config["aligned_share_all"]:
                state = direction+"_sync"
        if state=="broad_unspecified" and min(bullish,bearish)/hot>=config["mixed_min_each"]:
            state = "mixed"
    return dict(state=state,expected=expected,valid=n,hot=hot,bullish=bullish,bearish=bearish,
                coverage=n/expected,heat_share=hot/n if n else np.nan,
                bullish_among_hot=bullish/hot if hot else np.nan,bearish_among_hot=bearish/hot if hot else np.nan)


def catalogue(features, clock, start, end, config):
    """Train cutpoints on preceding years only. Reclassify the year-boundary anchor."""
    observed = features[[*STATE,"post_rate_change","current_net"]].notna().all(axis=1)
    positions = pd.Series(np.arange(len(clock)),index=clock)
    results, contributors, frontiers = [],[],[]
    for (sector,rows) in features.groupby("sector",sort=True):
        for year in range(pd.Timestamp(start).year,pd.Timestamp(end).year+1):
            boundary = pd.Timestamp(year,1,1)
            anchor = clock[clock.searchsorted(boundary)-1]
            train = rows.loc[observed & rows.date.lt(boundary)]
            if train.empty:
                raise ValueError("Initial calibration year required")
            heat = max(0.,float(train.heat.quantile(config["heat_quantile"])))
            direction = float(train.direction.abs().quantile(config["direction_quantile"]))
            values = rows[rows.date.between(anchor,min(pd.Timestamp(year,12,31),pd.Timestamp(end)))]
            frontiers.append(dict(sector=sector,year=year,training_rows=len(train),last_training_date=train.date.max(),
                                  heat_cutoff=heat,direction_cutoff=direction))
            for date,part in values.groupby("date",sort=True):
                valid = part.loc[observed].copy()
                valid["hot"] = valid.heat.gt(heat)
                valid["bullish"] = valid.hot & valid.current_net.gt(0) & valid.direction.gt(direction)
                valid["bearish"] = valid.hot & valid.current_net.lt(0) & valid.direction.lt(-direction)
                result = describe_day(valid,len(part),config)
                top = valid.loc[valid.post_rate_change.gt(0)].nlargest(config["remove_top"],"post_rate_change")
                if len(top) and len(part)>len(top):
                    total = valid.post_rate_change.clip(lower=0).sum()
                    without = describe_day(valid.drop(top.index),len(part)-len(top),config)
                    result.update(top_share=float(top.post_rate_change.sum()/total),
                                  without_top=without["state"],without_top_heat_share=without["heat_share"],
                                  without_top_bullish_among_hot=without["bullish_among_hot"],
                                  without_top_bearish_among_hot=without["bearish_among_hot"])
                else:
                    result.update(top_share=np.nan,without_top="uncertain",without_top_heat_share=np.nan,
                                  without_top_bullish_among_hot=np.nan,without_top_bearish_among_hot=np.nan)
                results.append(dict(sector=sector,date=date,rule_year=year,**result))
                if date>=boundary and result["state"] in SYNC:
                    contributors.extend(top[["code","post_rate_change","hot","bullish","bearish"]]
                                        .assign(sector=sector,date=date).to_dict("records"))
    panel = pd.DataFrame(results).sort_values(["sector","rule_year","date"])
    panel["position"] = panel.date.map(positions)
    grouped = panel.groupby(["sector","rule_year"],sort=False)
    previous = grouped.state.shift()
    contiguous = grouped.position.diff().eq(1)
    panel["entry"] = contiguous & previous.ne("uncertain") & panel.state.ne(previous)
    panel["retained"] = panel.state.isin(SYNC) & panel.without_top.eq(panel.state)
    panel = panel.loc[panel.date.dt.year.eq(panel.rule_year) & panel.date.between(start,end)]
    return panel.reset_index(drop=True),pd.DataFrame(contributors),pd.DataFrame(frontiers)


MATCH = ["heat_share","past_relative","past_benchmark","volatility"]


def pair_events(paths, config, audit=None):
    """Nearest prespecified match within the same sector and calendar half-year."""
    sync = paths[paths.entry & paths.state.isin(SYNC)].sort_values(["vintage","date","sector"])
    controls = paths[paths.entry & paths.state.eq("mixed")]
    limits = np.array([config["max_heat_difference"],config["max_relative_return_difference"],
                       config["max_benchmark_return_difference"],config["max_volatility_difference"]])
    used,history = set(),[]
    for i,row in sync.iterrows():
        pool = controls[controls.vintage.eq(row.vintage) & controls.sector.eq(row.sector) &
                        controls.halfyear.eq(row.halfyear) & ~controls.index.isin(used)]
        same_halfyear = len(pool)
        pool = pool[pool.position.sub(row.position).abs().ge(config["minimum_event_gap"])]
        differences = (pool[MATCH]-row[MATCH].astype(float)).abs()/limits
        candidates = differences[differences.le(1).all(axis=1)].sum(axis=1).sort_values(kind="stable")
        if audit is not None:
            eligible = differences.le(1).cummin(axis=1).sum()
            audit.append(dict(vintage=row.vintage,sector=row.sector,date=row.date,
                              same_halfyear=same_halfyear,date_gap=len(pool),
                              matched_heat=int(eligible.heat_share),matched_relative=int(eligible.past_relative),
                              matched_benchmark=int(eligible.past_benchmark),matched_volatility=int(eligible.volatility)))
        if not candidates.empty:
            key = candidates.index[0]
            used.add(key)
            history.append(dict(sync_id=i,control_id=key,vintage=row.vintage,sector=row.sector,halfyear=row.halfyear,
                                sync_date=row.date,control_date=pool.loc[key,"date"],retained=row.retained,
                                direction=1 if row.state=="bullish_sync" else -1,distance=float(candidates.iloc[0])))
    return pd.DataFrame(history,columns=["sync_id","control_id","vintage","sector","halfyear","sync_date",
                                        "control_date","retained","direction","distance"])


def pair_paths(paths, pairs, config):
    axis = list(range(-config["previous"],config["forward"]+1))
    records = []
    for series in ["raw","relative"]:
        columns = [f"{series}_{day}" for day in axis]
        orientation = pairs.direction.to_numpy()[:,None]
        first = paths.loc[pairs.sync_id,columns].to_numpy()*orientation
        second = paths.loc[pairs.control_id,columns].to_numpy()*orientation
        for day, a, b in zip(axis,first.T,second.T,strict=True):
            records.append(pairs.assign(day=day,series=series,sync_path=a,control_path=b,difference=a-b))
    return pd.concat(records,ignore_index=True)


def curves(differences, config):
    """Resample calendar half-years within each vintage with all sectors synchronized."""
    results = []
    for (series,day),frame in differences.groupby(["series","day"],sort=True):
        for label in ["all",*sorted(frame.vintage.unique())]:
            subset = frame if label=="all" else frame[frame.vintage.eq(label)]
            rng = np.random.default_rng(config["seed"])
            contributions, denominators = [],[]
            for _,vintage in subset.groupby("vintage",sort=True):
                blocks = vintage.groupby("halfyear").difference.agg(["sum","count"]).to_numpy()
                draw = rng.integers(0,len(blocks),size=(config["bootstrap_repetitions"],len(blocks)))
                replay = blocks[draw].sum(axis=1)
                contributions.append(replay[:,0])
                denominators.append(replay[:,1])
            enough = subset.halfyear.nunique()>=2 and all(
                group.halfyear.nunique()>=2 for _,group in subset.groupby("vintage"))
            lo,hi = (np.quantile(np.sum(contributions,axis=0)/np.sum(denominators,axis=0),[.025,.975])
                     if enough else [np.nan,np.nan])
            results.append(dict(vintage=label,series=series,day=day,pairs=len(subset),
                                halfyears=subset.halfyear.nunique(),sectors=subset.sector.nunique(),
                                sync=subset.sync_path.mean(),control=subset.control_path.mean(),
                                difference=subset.difference.mean(),low=lo,high=hi))
    return pd.DataFrame(results)


def verdict(pairs, estimates, config):
    enough = (len(pairs)>=config["minimum_pairs"] and pairs.sector.nunique()>=config["minimum_sectors"]
              and pairs.halfyear.nunique()>=config["minimum_halfyears"]
              and set(pairs.vintage)=={"early","late"}
              and pairs.groupby("vintage").halfyear.nunique().ge(2).all())
    if not enough:
        return "insufficient_matched_episodes"
    target = estimates[estimates.series.eq("relative") & estimates.day.eq(config["main_horizon"])]
    overall = target[target.vintage.eq("all")].iloc[0]
    return ("candidate_for_independent_validation" if overall.low>0 and target.difference.gt(0).all()
            else "no_reproducible_predictive_increment")
