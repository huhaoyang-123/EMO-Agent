"""Pre-registered, paired evaluation of the cross-industry company pilot."""
import numpy as np
import pandas as pd

from emo_agent.company import ARMS, PanelLogit, daily_weights, features_for, split_panel
from emo_agent.stability import bootstrap_indices

MODELS = ["prior", "A", "B", "C"]
KEYS = ["fold", "horizon", "sector", "code", "date", "label_end_date"]


def fit_folds(panel, membership, config, folds):
    """Fit all arms jointly across companies on each fold's verified rows."""
    predictions, coefficients = [], []
    for fold in folds:
        for horizon in config["horizons"]:
            h = f"target_{horizon}"
            end = f"label_end_date_{horizon}"
            train, test = split_panel(panel, horizon, fold)
            registered = membership[
                membership.fold.eq(fold["name"]) & membership.horizon.eq(horizon)
            ]
            for stage, frame in (("train", train), ("evaluation", test)):
                selected = registered.loc[registered.stage.eq(stage)]
                columns = ["sector", "code", "date", "label_end_date"]
                actual = frame.rename(columns={end: "label_end_date"})[columns]
                pd.testing.assert_frame_equal(
                    actual.sort_values(columns).reset_index(drop=True),
                    selected[columns].sort_values(columns).reset_index(drop=True),
                    check_dtype=False,
                )
            result = test[["sector", "code", "date", end, h, "company_attention_band"]].rename(
                columns={h: "actual", end: "label_end_date", "company_attention_band": "attention_band"}
            )
            result["fold"] = fold["name"]
            result["horizon"] = horizon
            result["prior"] = np.average(train[h], weights=daily_weights(train))
            for arm, source_arm in zip(MODELS[1:], ARMS, strict=True):
                features = features_for(config, "company", source_arm)
                model = PanelLogit(features, True, C=config["C"], seed=config["seed"]).fit(train, train[h])
                result[arm] = model.predict_proba(test)[:, 1]
                coefficients.extend(
                    dict(fold=fold["name"], horizon=horizon, arm=arm, **row)
                    for row in model.coefficients()
                )
            predictions.append(result)
            print(f'{fold["name"]} h={horizon}: {len(train):,} train / {len(test):,} evaluation', flush=True)
    result = pd.concat(predictions, ignore_index=True)
    validate_predictions(result)
    return result, pd.DataFrame(coefficients)


def validate_predictions(frame):
    if frame.duplicated(KEYS).any() or not frame.actual.isin([0, 1]).all():
        raise ValueError("Duplicate prediction key or invalid outcome")
    values = frame[MODELS].to_numpy()
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Invalid probability")


def daily_metrics(frame, threshold):
    rows = frame[["fold", "date", "sector", "actual"]].copy()
    for model in MODELS:
        rows[f"brier_{model}"] = (frame[model] - frame.actual)**2
        rows[f"accuracy_{model}"] = (frame[model].ge(threshold) == frame.actual).astype(float)
    return rows.groupby(["fold", "date", "sector"], sort=True).mean()


def summaries(predictions, config):
    """Summarize per-market daily means and bootstrap those means in paired dates."""
    output = []
    optical = "optical"
    universe = list(config["sectors"])
    groups = ["all", *config["attention_bands"], "unknown"]
    for h, scores in predictions.groupby("horizon", sort=True):
        for band in groups:
            rows = scores if band == "all" else scores[scores.attention_band.eq(band)]
            if rows.empty:
                continue
            daily = daily_metrics(rows, config["threshold"])
            for quarter in ["all", *sorted(scores.fold.unique())]:
                observations = rows if quarter == "all" else rows[rows.fold.eq(quarter)]
                selected = daily if quarter == "all" else daily.loc[daily.index.get_level_values("fold") == quarter]
                if selected.empty:
                    continue
                grid = selected.unstack("sector")
                drawn = bootstrap_indices(grid.index.get_level_values("fold"), config["bootstrap_repetitions"],
                                          config["bootstrap_block_length"], config["seed"])
                # The same date indices sample every sector. Use sector-specific available dates.
                existing = set(grid.columns.get_level_values("sector"))
                targets = [(sector, [sector]) for sector in [*universe, optical] if sector in existing]
                if set(universe) <= existing:
                    if band == "all" and grid["actual"][universe].isna().any().any():
                        raise ValueError("Cross-industry evaluation dates differ")
                    targets.extend([("total", universe), *[(f"without_{s}", [i for i in universe if i != s])
                                                           for s in universe]])
                for name, sectors in targets:
                    sub = observations[observations.sector.isin(sectors)]
                    row = dict(horizon=int(h), band=band, quarter=quarter, sector=name, n=len(sub),
                               dates=sub.date.nunique(), companies=sub.code.nunique())
                    values = set(grid["actual"][sectors].notna().sum())
                    if min(values) < 1:
                        raise ValueError("Empty sector in date grid")
                    for key in grid.columns.get_level_values(0).unique():
                        row[key] = float(grid[key][sectors].mean().mean())
                    for old, new in [("A", "B"), ("B", "C"), ("A", "C"), ("prior", "C")]:
                        diffs = (grid[f"brier_{old}"][sectors] - grid[f"brier_{new}"][sectors]).to_numpy()
                        resampled = diffs[drawn]
                        counts = np.isfinite(resampled).sum(axis=1)
                        complete = (counts > 0).all(axis=1)
                        averages = resampled[complete]
                        if complete.any():
                            estimates = (np.nansum(averages, axis=1) / counts[complete]).mean(axis=1)
                            lo, hi = np.quantile(estimates, config["interval_quantiles"])
                        else:
                            lo, hi = np.nan, np.nan
                        suffix = f"{new}_vs_{old}"
                        row.update({f"gain_{suffix}": row[f"brier_{old}"] - row[f"brier_{new}"],
                                    f"low_{suffix}": lo, f"high_{suffix}": hi,
                                    f"accuracy_pp_{suffix}": 100*(row[f"accuracy_{new}"] - row[f"accuracy_{old}"])})
                    output.append(row)
    return pd.DataFrame(output)


def verdict(scores, config):
    primary = scores[scores.horizon.eq(config["primary_horizon"])]
    sector_index = list(config["sectors"])
    gain = "gain_C_vs_B"

    def counts(band):
        frame = primary[primary.band.eq(band)]
        sectors = frame.loc[frame.quarter.eq("all") & frame.sector.isin(sector_index)].set_index("sector")[gain]
        quarters = frame.loc[frame.quarter.ne("all") & frame.sector.eq("total")].set_index("quarter")[gain]
        return sectors, quarters

    sectors, quarters = counts("all")
    if set(sectors.index) != set(sector_index) or len(quarters) != 6:
        raise ValueError("Decision requires all selected industries and six quarters")
    full = primary[primary.band.eq("all") & primary.quarter.eq("all")].set_index("sector")
    best = sectors.idxmax()
    conditions = {
        "positive_gain": bool(full.loc["total", gain] > 0),
        "positive_lower_bound": bool(full.loc["total", "low_C_vs_B"] > 0),
        "enough_sectors": bool((sectors > 0).sum() >= config["minimum_positive_sectors"]),
        "enough_quarters": bool((quarters > 0).sum() >= config["minimum_positive_quarters"]),
        "positive_without_best": bool(full.loc[f"without_{best}", gain] > 0),
    }
    clues = {}
    for band in config["attention_bands"]:
        band_sectors, band_quarters = counts(band)
        positive_sectors = band_sectors[band_sectors > 0].index.tolist()
        positive_quarters = band_quarters[band_quarters > 0].index.tolist()
        clues[band] = dict(
            positive_sectors=positive_sectors, positive_quarters=positive_quarters,
            passes=len(positive_sectors) >= config["minimum_positive_sectors"] and
                   len(positive_quarters) >= config["minimum_positive_quarters"],
        )
    action = ("expand" if all(conditions.values()) else
              "independent_validation" if any(row["passes"] for row in clues.values()) else "stop")
    return dict(action=action, conditions=conditions, positive_sectors=sectors[sectors > 0].index.tolist(),
                positive_quarters=quarters[quarters > 0].index.tolist(), best_sector=best,
                gain_without_best=float(full.loc[f"without_{best}", gain]), attention=clues)
