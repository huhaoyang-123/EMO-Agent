"""Quarterly state-entry events, matched price paths and paired block inference."""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from emo_agent.state_experiment import assign_states, bootstrap, means
from emo_agent.state_returns import STATE

METRICS = ["early", "late", "max_drawdown", "relative_volatility"]


def classify(panel, folds, state_config, path_config, clock):
    """Use each fold's training cutpoints for both days used to detect entry."""
    assignments = []
    initial = pd.Timestamp(state_config["prediction_start"])
    codes = pd.Series(np.arange(len(clock)), index=clock)
    for fold in folds:
        cutoff = pd.Timestamp(fold["train_end"])
        end = pd.Timestamp(fold["evaluation_end"])
        train = panel[panel.eligible & panel.date.ge(initial) & panel.label_end.le(cutoff)]
        heat = train.heat.quantile(state_config["heat_quantile"])
        direction = train.direction.quantile([1/3, 2/3]).tolist()
        trend = train.relative_20.quantile([1/3, 2/3])
        volatility = train.volatility_20.median()
        hot_heat = train.loc[train.heat.gt(heat), "heat"].median()
        if not assignments:
            scaler = StandardScaler().fit(train[STATE])
            km = KMeans(n_clusters=state_config["clusters"], n_init=state_config["cluster_initializations"],
                        random_state=path_config["seed"]).fit(scaler.transform(train[STATE]))
        anchor = clock[clock.searchsorted(cutoff, side="right")-1]
        rows = panel[panel.available & panel.date.between(anchor, end)].copy()
        rows.sort_values(["code","date"], inplace=True)
        rows["state"] = assign_states(rows, heat, direction)
        rows["cluster"] = km.predict(scaler.transform(rows[STATE]))
        rows["hot"] = rows.heat.gt(heat)
        rows["trend"] = np.searchsorted(trend, rows.relative_20, side="left")
        rows["volatility"] = rows.volatility_20.gt(volatility).astype(int)
        rows["heat_bin"] = rows.heat.gt(hot_heat).astype(int)
        rows["has_controls"] = rows[["relative_20","volatility_20"]].notna().all(axis=1)
        prior = rows.groupby(["code","sector"], sort=False)[["date","state","cluster","hot"]].shift()
        contiguous = (rows.date.map(codes)-prior.date.map(codes)).eq(1)
        rows["entry"] = contiguous & rows.state.ne(prior.state)
        rows["cluster_entry"] = contiguous & rows.cluster.ne(prior.cluster)
        rows["heat_case"] = np.where(contiguous & prior.hot.eq(False),
                                     np.where(rows.hot,"rise","ordinary"), "")
        rows["tone_case"] = np.select([rows.entry & rows.state.eq("hot_bullish"),
                                       rows.entry & rows.state.eq("hot_bearish")],
                                      ["bullish","bearish"], default="")
        rows["fold"] = fold["name"]
        assignments.append(rows.loc[rows.date.gt(cutoff), ["fold","date","code","sector","state","cluster",
            "entry","cluster_entry","heat_case","tone_case","trend","volatility","heat_bin","has_controls"]])
    return pd.concat(assignments, ignore_index=True), scaler.inverse_transform(km.cluster_centers_)


def path_names(config, prefix):
    return [f"{prefix}_{day}" for day in range(-config["previous"], config["forward"]+1)]


def windows(clock, dates, price, reference, config, asset_daily=None):
    """Build price and benchmark paths on the same fixed complete windows."""
    before, after = config["previous"], config["forward"]
    size = before + after + 1
    at = clock.get_indexer(dates)
    in_range = (at >= before) & (at+after < len(clock))
    positions = at[in_range]-before
    p = sliding_window_view(price.to_numpy(dtype=float), size)[positions]
    # The return of the first date belongs to the interval before the chart.
    ref = sliding_window_view(reference.to_numpy(dtype=float), size)[positions,1:]
    valid = np.isfinite(p).all(axis=1) & (p>0).all(axis=1)
    valid &= np.isfinite(ref).all(axis=1) & (ref>-1).all(axis=1)
    if asset_daily is not None:
        daily = sliding_window_view(asset_daily.to_numpy(dtype=float), size)[positions,1:]
        valid &= np.isfinite(daily).all(axis=1) & (daily>-1).all(axis=1)
    p, ref = p[valid], ref[valid]
    asset = p/p[:,[before]]
    gross = np.column_stack([np.ones(len(ref)), (1+ref).cumprod(axis=1)])
    bench = gross/gross[:,[before]]
    early = before+config["early"]
    post = asset[:,before:]
    data = np.column_stack([
        asset-1, asset-bench, asset[:,early]-bench[:,early],
        asset[:,-1]/asset[:,early]-bench[:,-1]/bench[:,early],
        (1-post/np.maximum.accumulate(post,axis=1)).max(axis=1),
        (post[:,1:]/post[:,:-1] - bench[:,before+1:]/bench[:,before:-1]).std(axis=1,ddof=1),
    ])
    return pd.DataFrame(data, index=dates[in_range][valid],
                        columns=[*path_names(config,"raw"),*path_names(config,"relative"),*METRICS])


def collect_windows(assignments, clock, config):
    wanted = {name: {key:pd.DatetimeIndex(part.date) for key,part in frame.groupby(["sector","code"])}
              for name, frame in assignments.items()}
    pieces = {name:[] for name in assignments}

    def record(name, sector, code, price, reference, asset_daily=None):
        dates = wanted[name].get((sector,code))
        if dates is not None:
            table = windows(clock, dates, price, reference, config, asset_daily)
            pieces[name].append(table.assign(code=code, sector=sector).rename_axis("date").reset_index())

    return record, pieces


def matching_table(paths, comparison, company, columns, extra_strata=()):
    choice, first, second = (("heat_case","rise","ordinary") if comparison=="heat" else
                              ("tone_case","bullish","bearish"))
    strata = ["fold","sector","trend","volatility",*extra_strata]
    if comparison=="tone":
        strata.append("heat_bin")
    if company:
        strata.append("date")
    frame = paths[paths.has_controls & paths[choice].isin([first,second])].copy()
    matched = frame.groupby(strata, sort=True)[choice].transform("nunique").eq(2)
    subset = frame.loc[matched].rename(columns={choice:"arm"})
    # Retain calendar-date means within each matching cell for synchronized resampling.
    keys = list(dict.fromkeys([*strata,"date","arm"]))
    daily = subset.groupby(keys, sort=True)[columns].mean().reset_index()
    return subset, daily, strata, (first,second)


def bootstrap_mean(vector, counts):
    known = np.isfinite(vector)
    denominator = counts @ known.astype(float)
    return np.divide(counts @ np.where(known,vector,0),denominator,
                     out=np.full(denominator.shape,np.nan),where=denominator>0)


def industry_cells(daily, strata, arms, clock, counts, columns):
    indexed = daily.set_index(["fold","date"])
    points, draws = [], []
    for _, quarter in indexed.groupby(level="fold"):
        points_q, draws_q = [], []
        for _, cell in quarter.groupby([key for key in strata if key!="fold"]):
            curves, replays = [], []
            for arm in arms:
                vector = cell.loc[cell.arm.eq(arm), columns].reindex(clock).to_numpy()
                curves.append(means(vector,0))
                replays.append(bootstrap_mean(vector,counts))
            points_q.append(curves)
            draws_q.append(replays)
        rep = np.asarray(draws_q)
        valid = np.isfinite(rep).all(axis=1,keepdims=True)
        points.append(means(np.asarray(points_q),0))
        draws.append(means(np.where(valid,rep,np.nan),0))
    return means(np.asarray(points),0), means(np.asarray(draws),0)


def aggregate(daily, strata, arms, dates, config, company, columns, adjusted_tests=8):
    records = []
    for fold in ["all", *dates.fold.unique()]:
        active = dates if fold=="all" else dates[dates.fold.eq(fold)]
        clock = pd.MultiIndex.from_frame(active[["fold","date"]].drop_duplicates().sort_values(["fold","date"]))
        indices = bootstrap(clock.get_level_values("fold"),config)
        counts = np.zeros((len(indices),len(clock)))
        np.add.at(counts,(np.arange(len(indices))[:,None],indices),1)
        selected = daily if fold=="all" else daily[daily.fold.eq(fold)]
        pools = {}
        for sector, rows in selected.groupby("sector"):
            if company:
                # Both arms always exist in each selected company-date matching cell.
                by_arm = rows.groupby(["fold","date","arm"])[columns].mean()
                vectors = np.stack([by_arm.xs(arm,level="arm").reindex(clock).to_numpy() for arm in arms])
                pools[sector] = (means(vectors,1), np.stack([bootstrap_mean(v,counts) for v in vectors]))
            else:
                pools[sector] = industry_cells(rows,strata,arms,clock,counts,columns)
        if not pools:
            continue
        points, draws = zip(*pools.values())
        pools["total"] = (means(np.array(points),0), means(np.array(draws),0))
        for sector,(point,repeated) in pools.items():
            differences = repeated[0]-repeated[1]
            for i,key in enumerate(columns):
                sample = differences[:,i]
                sample = sample[np.isfinite(sample)]
                lo,hi = np.quantile(sample,[.025,.975]) if len(sample) else [np.nan,np.nan]
                tail = .025/adjusted_tests
                adj_lo,adj_hi = (np.quantile(sample,[tail,1-tail]) if key in METRICS and len(sample)
                                 else (np.nan,np.nan))
                records.append(dict(fold=fold,sector=sector,outcome=key,arm1=point[0,i],arm2=point[1,i],
                                    difference=point[0,i]-point[1,i],low=lo,high=hi,
                                    adjusted_low=adj_lo,adjusted_high=adj_hi,draws=len(sample)))
    return pd.DataFrame(records)


def criteria(result, config):
    if result.empty:
        return {metric:{"status":"insufficient_coverage"} for metric in METRICS}
    verdict = {}
    for metric in METRICS:
        rows = result[result.outcome.eq(metric)]
        overall = rows[rows.fold.eq("all") & rows.sector.eq("total")].iloc[0]
        sectors = rows[rows.fold.eq("all") & rows.sector.ne("total")]
        folds = rows[rows.fold.ne("all") & rows.sector.eq("total")]
        direction = np.sign(overall.difference)
        nsector = int(np.sign(sectors.difference).eq(direction).sum())
        nfold = int(np.sign(folds.difference).eq(direction).sum())
        enough = len(sectors)>=config["minimum_positive_industries"] and len(folds)>=config["minimum_quarters"]
        clear = overall.adjusted_low>0 or overall.adjusted_high<0
        repeated = nsector>=config["minimum_positive_industries"] and nfold>=config["minimum_quarters"]
        status = ("insufficient_coverage" if not enough else
                  "repeatable_difference" if clear and repeated else "not_confirmed")
        verdict[metric] = dict(status=status, same_direction_sectors=nsector, same_direction_folds=nfold,
                               sectors=len(sectors), folds=len(folds), difference=float(overall.difference))
    return verdict
