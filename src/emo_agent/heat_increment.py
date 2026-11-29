"""Matched and chronological tests of five-day heat-entry information."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from emo_agent.state_experiment import bootstrap, means
from emo_agent.state_paths import aggregate, bootstrap_mean, matching_table

OLD = ["pre5"]
TIMING = [*OLD, "event_bin", "previous_bin"]
FULL = [*TIMING, "volume_bin"]
COLUMNS = ["early"]


def relative_return(paths, first, last):
    """Compounded stock return less compounded benchmark return over the same interval."""
    a, b = (1+paths[f"raw_{step}"] for step in (first,last))
    ref_a, ref_b = (1+paths[f"raw_{step}"]-paths[f"relative_{step}"] for step in (first,last))
    return b/a - ref_b/ref_a


def volume_surprise(prices, calendar, config):
    wide = prices.pivot(index="date",columns="code",values="Dnshrtrd").reindex(calendar)
    baseline = wide.shift(1).rolling(config["volume_history"],min_periods=config["minimum_volume_days"]).median()
    surprise = np.log1p(wide.where(wide.gt(0)))-np.log1p(baseline)
    return surprise.stack(future_stack=True).rename("volume_shock").reset_index()


def features(paths, volume, config):
    result = paths.copy()
    result["past5"] = relative_return(paths,-5,0)
    result["past4"] = relative_return(paths,-5,-1)
    result["event_return"] = relative_return(paths,-1,0)
    result["pre5"] = pd.cut(result.past5,[-np.inf,*config["pre5_bins"],np.inf],labels=False)
    edges = [-np.inf,*config["daily_return_bins"],np.inf]
    result["event_bin"] = pd.cut(result.event_return,edges,labels=False)
    result["previous_bin"] = pd.cut(result.past4,edges,labels=False)
    result = result.merge(volume,on=["date","code"],how="left",validate="one_to_one")
    result["volume_bin"] = result.volume_shock.gt(0).astype(int).where(result.volume_shock.notna())
    return result


def matched_diagnostic(frame, clock, config, resample=True):
    """Compare amount of loss explained by controls and by changing the sample."""
    with_volume = frame.loc[frame.volume_shock.notna()]
    strict, *_ = matching_table(frame,"heat",True,COLUMNS,extra_strata=OLD)
    common, *_ = matching_table(with_volume,"heat",True,COLUMNS,extra_strata=FULL)
    common_scope = common.rename(columns={"arm":"heat_case"})
    summaries, counts = [], []
    for label, scope, controls in [("strict",frame,OLD),("strict_common",common_scope,OLD),
                                    ("timing_common",common_scope,TIMING),("volume_common",common_scope,FULL)]:
        subset, daily, strata, arms = matching_table(scope,"heat",True,COLUMNS,extra_strata=controls)
        if label=="strict" and len(subset)!=len(strict):
            raise ValueError("Strict matching changed")
        if label!="strict" and len(subset)!=len(common):
            raise ValueError("Common support changed between control groups")
        counts.append(dict(model=label,rows=len(subset),dates=subset.date.nunique(),
                           rise=int(subset.arm.eq("rise").sum()),ordinary=int(subset.arm.eq("ordinary").sum())))
        if subset.empty:
            continue
        if resample:
            estimate = aggregate(daily,strata,arms,clock,config,True,COLUMNS,adjusted_tests=4)
        else:
            by_sector = daily.groupby(["sector","date","arm"]).early.mean().groupby(["sector","arm"]).mean().unstack()
            overall = by_sector.mean().to_frame().T.rename(index={0:"total"})
            estimate = pd.concat([by_sector,overall]).rename_axis("sector").reset_index()
            estimate = estimate.rename(columns={"rise":"arm1","ordinary":"arm2"})
            estimate["difference"] = estimate.arm1-estimate.arm2
        summaries.append(estimate.assign(model=label))
    summary = pd.concat(summaries,ignore_index=True) if summaries else pd.DataFrame()
    return summary,pd.DataFrame(counts),strict


def fit_walk_forward(frame, folds, calendar, config):
    frame = frame.dropna(subset=["volume_shock"]).copy()
    frame["label_end"] = frame.date.map(pd.Series(calendar,index=calendar).shift(-config["horizon"]))
    frame["heating"] = frame.arm.eq("rise").astype(int)
    past = ["past_relative_20","volatility_20","past5"]
    additional = ["event_return","past4","volume_shock"]
    absolute = [column+"_abs" for column in additional]
    frame[absolute] = frame[additional].abs()
    market = [*past,*additional,*absolute]
    output, audit = [], []
    for fold in folds[1:]:
        cutoff = pd.Timestamp(fold["train_end"])
        train = frame[frame.label_end.le(cutoff)]
        test = frame[frame.fold.eq(fold["name"])]
        if train.empty or test.empty or train.date.ge(cutoff).any():
            raise ValueError(f"Invalid temporal split in {fold['name']}")
        scores = test[["date","code","sector","fold","label_end","early","heating"]].copy()
        for name, columns in [("past",past),("market",market),("market_heat",[*market,"heating"])]:
            predictor = make_pipeline(StandardScaler(),Ridge(alpha=config["ridge_alpha"]))
            scores[name] = predictor.fit(train[columns],train.early).predict(test[columns])
        output.append(scores)
        audit.append(dict(fold=fold["name"],training_rows=len(train),test_rows=len(test),
                          latest_training_label=str(train.label_end.max().date())))
    return pd.concat(output,ignore_index=True),pd.DataFrame(audit)


def predictive_scores(predictions, config):
    columns = ["past","market","market_heat"]
    losses = predictions[["fold","date","sector"]].copy()
    for column in columns:
        losses[column] = (predictions[column]-predictions.early)**2
    groups = losses.groupby(["fold","date","sector"])[columns].mean().unstack("sector")
    records = []
    for fold in ["all",*predictions.fold.unique()]:
        days = groups if fold=="all" else groups.loc[groups.index.get_level_values("fold")==fold]
        indices = bootstrap(days.index.get_level_values("fold"),config)
        multiplicity = np.zeros((len(indices),len(days)))
        np.add.at(multiplicity,(np.arange(len(indices))[:,None],indices),1)
        for before,after in [("past","market"),("market","market_heat")]:
            delta = days[before]-days[after]
            for sector in ["total",*delta.columns]:
                keys = list(delta.columns) if sector=="total" else [sector]
                samples = means(bootstrap_mean(delta[keys].to_numpy(),multiplicity),1)
                intervals = np.quantile(samples[np.isfinite(samples)],[.025,.975])
                records.append(dict(fold=fold,sector=sector,baseline=before,model=after,
                                    mse_before=days[before][keys].mean().mean(),
                                    mse_after=days[after][keys].mean().mean(),
                                    gain=delta[keys].mean().mean(),low=intervals[0],high=intervals[1]))
    return pd.DataFrame(records)
