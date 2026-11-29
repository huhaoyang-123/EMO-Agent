"""Frozen quarterly comparisons for 20-day relative returns."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from emo_agent.stability import bootstrap_indices
from emo_agent.state_returns import CONTROL, STATE, STATES

MODELS = ["A", "B", "C", "D"]


def assign_states(frame, heat, direction):
    hot = np.where(frame.heat.gt(heat), "hot", "ordinary")
    tone = np.select([frame.direction.lt(direction[0]), frame.direction.gt(direction[1])],
                     ["bearish", "bullish"], default="normal")
    return pd.Series([f"{a}_{b}" for a, b in zip(hot, tone, strict=True)], index=frame.index)


def experiment(panel, folds, config):
    evaluated = []
    audit = []
    findings = []
    start = pd.Timestamp(config["prediction_start"])
    stop = pd.Timestamp(config["prediction_end"])
    for fold in folds:
        cutoff = pd.Timestamp(fold["train_end"])
        final = min(stop, pd.Timestamp(fold["evaluation_end"]))
        train = panel[panel.eligible & panel.date.between(start, cutoff) & panel.label_end.le(cutoff)]
        holdout = panel[panel.date.gt(cutoff) & panel.date.le(final)].copy()
        if train.empty or holdout.empty:
            raise ValueError(f"Empty fold: {fold['name']}")
        candidates = holdout[STATE].notna().all(axis=1)
        heat = float(train.heat.quantile(config["heat_quantile"]))
        direction = train.direction.quantile([1/3, 2/3]).tolist()
        price = train.relative_20.quantile([1/3, 2/3]).tolist()
        holdout.loc[candidates, "state"] = assign_states(holdout.loc[candidates], heat, direction)
        holdout["return_stratum"] = np.searchsorted(price, holdout.relative_20, side="right")
        holdout.loc[holdout.relative_20.isna(), "return_stratum"] = -1
        holdout["fold"] = fold["name"]
        findings.append(holdout[["fold","date","code","sector","state","return_stratum","target","eligible"]])
        test = holdout.loc[holdout.eligible]
        if test.empty or test.label_end.le(test.date).any():
            raise ValueError(f"Invalid holdout: {fold['name']}")
        state_scaler = StandardScaler().fit(train[STATE])
        km = KMeans(n_clusters=config["clusters"], n_init=config["cluster_initializations"],
                    random_state=config["seed"]).fit(state_scaler.transform(train[STATE]))
        labels = km.predict(state_scaler.transform(test[STATE]))
        values = [*CONTROL, *STATE]
        scaler = StandardScaler().fit(train[values])
        numeric_train, numeric_test = scaler.transform(train[values]), scaler.transform(test[values])
        train_states = assign_states(train, heat, direction)
        number = len(CONTROL) + 1
        matrices = [
            (numeric_train[:, :number], numeric_test[:, :number]),
            (numeric_train, numeric_test),
            (np.column_stack([numeric_train, np.column_stack([train_states.eq(s) for s in STATES])]),
             np.column_stack([numeric_test, np.column_stack([test.state.eq(s) for s in STATES])])),
            (np.column_stack([numeric_train, np.eye(config["clusters"])[km.labels_]]),
             np.column_stack([numeric_test, np.eye(config["clusters"])[labels]])),
        ]
        predictions = test[["date","code","sector","label_end","target","state","fold"]].assign(cluster=labels)
        for name, (x_train, x_test) in zip(MODELS, matrices, strict=True):
            predictions[name] = Ridge(alpha=config["ridge_alpha"]).fit(x_train, train.target).predict(x_test)
        evaluated.append(predictions)
        audit.append(dict(fold=fold["name"], train=len(train), test=len(test), test_dates=test.date.nunique(),
                          train_max_label=train.label_end.max().strftime("%Y-%m-%d"),
                          test_max_label=test.label_end.max().strftime("%Y-%m-%d"), heat=heat,
                          direction=direction, return_strata=price, cluster_centers=km.cluster_centers_.tolist()))
    return pd.concat(evaluated, ignore_index=True), pd.concat(findings, ignore_index=True), audit


def bootstrap(folds, config):
    return bootstrap_indices(folds, config["bootstrap_repetitions"], config["bootstrap_block_days"], config["seed"])


def means(array, axis):
    count = np.isfinite(array).sum(axis=axis)
    return np.divide(np.nansum(array, axis=axis), count,
                     out=np.full(count.shape, np.nan, dtype=float), where=count > 0)


def interval(draws):
    valid = draws[np.isfinite(draws)]
    return np.quantile(valid, [.025,.975]).tolist() if len(valid) else [None,None]


def score(predictions, config):
    p = predictions.copy()
    for model in MODELS:
        p[model] = (p[model]-p.target)**2
    daily = p.groupby(["fold","date","sector"])[MODELS].mean().unstack("sector")
    sectors = sorted(p.sector.unique())
    result = []
    for fold in ["all", *p.fold.unique()]:
        grid = daily if fold == "all" else daily.loc[daily.index.get_level_values("fold") == fold]
        indices = bootstrap(grid.index.get_level_values("fold"), config)
        for sector in ["total", *sectors]:
            selection = sectors if sector == "total" else [sector]
            if not grid["A"][selection].notna().any().all():
                continue
            scores = {arm: float(grid[arm][selection].mean().mean()) for arm in MODELS}
            for old, new in [("A","B"),("A","C"),("A","D"),("B","C"),("B","D"),("C","D")]:
                delta = (grid[old][selection]-grid[new][selection]).to_numpy()
                estimates = means(means(delta[indices], axis=1), axis=1)
                lo, hi = interval(estimates)
                result.append(dict(fold=fold, sector=sector, baseline=old, candidate=new, mse_baseline=scores[old],
                                   mse_candidate=scores[new], gain=scores[old]-scores[new], low=lo, high=hi))
    return pd.DataFrame(result)


def profiles(holdout, states, calendar):
    gaps = pd.Series(np.arange(len(calendar)), index=calendar)
    rows = holdout.dropna(subset=["state"]).sort_values(["code","date"]).copy()
    rows["ordinal"] = rows.date.map(gaps)
    rows["episode"] = (rows.code.ne(rows.code.shift()) | rows.state.ne(rows.state.shift()) |
                       rows.sector.ne(rows.sector.shift()) | rows.ordinal.diff().ne(1))
    result = []
    for label in states:
        subset = rows[rows.state.eq(label)]
        for sector in ["total", *sorted(holdout.sector.unique())]:
            g = subset if sector == "total" else subset[subset.sector.eq(sector)]
            y = g.loc[g.eligible, "target"]
            result.append(dict(state=label, sector=sector, observed=len(g), eligible=len(y), assets=g.code.nunique(),
                               dates=g.date.nunique(), episodes=int(g.episode.sum()), mean=y.mean(),
                               median=y.median(), wins=y.gt(0).mean(), q25=y.quantile(.25), q75=y.quantile(.75)))
    return pd.DataFrame(result)


def core_contrast(holdout, config, company):
    valid = holdout[holdout.eligible & holdout.state.isin(["hot_bullish","hot_bearish"])]
    keys = ["fold","sector","return_stratum"]
    index = ["fold","date"]
    paired = (valid.groupby([*keys,"date","state"]).target.mean().unstack("state")
              .reindex(columns=["hot_bullish","hot_bearish"]))
    if company:
        delta = (paired.hot_bullish-paired.hot_bearish).dropna()
        daily = delta.groupby(["fold","date","sector"]).mean().unstack("sector")
    else:
        daily = paired.unstack(["sector","return_stratum"]).reorder_levels([0,1,2], axis=1)
    clock = pd.MultiIndex.from_frame(holdout[index].drop_duplicates().sort_values(index))
    daily = daily.reindex(clock)
    rows = []
    for fold in ["all", *holdout.fold.unique()]:
        frame = daily if fold == "all" else daily.loc[daily.index.get_level_values("fold") == fold]
        if not len(frame):
            continue
        indices = bootstrap(frame.index.get_level_values("fold"), config)
        distributions, points, counts = {}, {}, {}
        for sector in sorted(holdout.sector.unique()):
            if company:
                if sector not in frame:
                    continue
                x = frame[sector].to_numpy()
                dates = int(np.isfinite(x).sum())
                if dates == 0:
                    continue
                point, draws = float(means(x,0)), means(x[indices],1)
            else:
                if sector not in frame.columns.get_level_values("sector"):
                    continue
                pos = frame["hot_bullish"][sector].to_numpy()
                neg = frame["hot_bearish"][sector].to_numpy()
                # Match within the same quarter and past-return stratum in every draw.
                contrasts = []
                boot = []
                dates = 0
                for q in frame.index.get_level_values("fold").unique():
                    mask = frame.index.get_level_values("fold") == q
                    a, b = pos[mask], neg[mask]
                    complete = np.isfinite(a).any(axis=0) & np.isfinite(b).any(axis=0)
                    if not complete.any():
                        continue
                    dates += int((np.isfinite(a[:,complete]) | np.isfinite(b[:,complete])).any(axis=1).sum())
                    contrasts.extend(means(a[:,complete],0)-means(b[:,complete],0))
                    sample = indices[:,mask]
                    boot.append(means(pos[sample][:,:,complete],1)-means(neg[sample][:,:,complete],1))
                if not contrasts:
                    continue
                point, draws = float(np.mean(contrasts)), means(np.concatenate(boot, axis=1),1)
            points[sector], distributions[sector], counts[sector] = point, draws, dates
        if points:
            points["total"] = float(np.mean(list(points.values())))
            distributions["total"] = means(np.column_stack(list(distributions.values())),1)
            counts["total"] = sum(counts.values())
        for sector, point in points.items():
            lo,hi = interval(distributions[sector])
            rows.append(dict(fold=fold, sector=sector, contrast=point, low=lo, high=hi, date_sector_count=counts[sector]))
    return pd.DataFrame(rows, columns=["fold","sector","contrast","low","high","date_sector_count"])


def decisions(scores, core, config):
    min_sectors = config["minimum_positive_industries"]
    min_folds = config["minimum_quarters"]
    full = core[(core.fold=="all") & core.sector.eq("total")]
    valid_folds = core[core.fold.ne("all") & core.sector.eq("total")]
    core_status = "insufficient_coverage"
    if len(full) and len(valid_folds)>=min_folds:
        r = full.iloc[0]
        sign = np.sign(r.contrast)
        by_sector = core[core.fold.eq("all") & core.sector.ne("total")]
        repeat = ((np.sign(by_sector.contrast)==sign).sum() >= min_sectors and
                  (np.sign(valid_folds.contrast)==sign).sum() >= min_folds)
        clear = (pd.notna(r.low) and r.low>0) or (pd.notna(r.high) and r.high<0)
        core_status = "repeatable_difference" if repeat and clear else "no_repeatable_difference"
    checks = {}
    for arm in ["C","D"]:
        comp = scores[scores.baseline.eq("B") & scores.candidate.eq(arm)]
        overall = comp[comp.fold.eq("all") & comp.sector.eq("total")].iloc[0]
        vs_a = scores[(scores.fold=="all") & (scores.sector=="total") &
                      (scores.baseline=="A") & (scores.candidate==arm)].iloc[0]
        positive_sectors = comp[comp.fold.eq("all") & comp.sector.ne("total") & comp.gain.gt(0)].sector.tolist()
        positive_folds = comp[comp.fold.ne("all") & comp.sector.eq("total") & comp.gain.gt(0)].fold.tolist()
        checks[arm] = dict(positive_sectors=positive_sectors, positive_folds=positive_folds,
                           passes=bool(overall.gain>0 and vs_a.gain>0 and overall.low>0 and
                                       len(positive_sectors)>=min_sectors and len(positive_folds)>=min_folds))
    winner = next((arm for arm in ["C","D"] if checks[arm]["passes"]), None)
    if all(check["passes"] for check in checks.values()):
        d_vs_c = scores[(scores.fold=="all") & (scores.sector=="total") & (scores.baseline=="C")].iloc[0]
        if d_vs_c.low > 0:
            winner = "D"
    return dict(core=core_status, core_eligible_folds=int(len(valid_folds)), model=winner, model_checks=checks,
                action="descriptive_only" if core_status!="repeatable_difference" else
                ("validate_independently" if winner else "retain_descriptive_result"))
