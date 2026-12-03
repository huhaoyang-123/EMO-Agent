"""Frozen follow-up to the historical expansion study."""
import argparse
import hashlib
import json
import platform
import re
import subprocess
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from emo_agent.company import daily_weights

from emo_agent.stability import bootstrap_indices
from emo_agent.state_returns import sentiment_features

ROOT = Path(__file__).resolve().parents[2]
HIST = ROOT / "outputs/historical_expansion_20261203_v1"
CONFIG = ROOT / "configs/closing_decomposition_v1.json"
STATE = ROOT / "configs/sentiment_state_20d_v1.json"
FOLDS = ROOT / "configs/company_pilot_v1.json"
CALENDARS = {
    "early": (ROOT / "data/derived/heat_early_v1/market/calendar.csv", "2019-01-02", "2023-01-31"),
    "recent": (ROOT / "data/input/market/trading_calendar.csv", "2023-10-09", "2026-07-07"),
}
KEY = ["fold", "code", "sector", "date"]
THRESHOLD = 0.5
GROUPS = {
    "attention": ("A0", {"B": "activity", "C": "relative_heat", "D": "heat_event", "E": "combined"}),
    "sentiment": ("A_attention", {"B": "level", "C": "change", "D": "combined"}),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def table(path, frame):
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def verify_inputs():
    manifest = read(HIST / "run_manifest.json")
    for name, expected in manifest["artifacts_sha256"].items():
        if digest(HIST / name) != expected:
            raise ValueError(f"Archived result has changed: {name}")
    inputs = read(CONFIG)["input_sha256"]
    for name, expected in inputs.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Unapproved input revision: {name}")
    panel = HIST / "company_days_candidate.parquet"
    accepted = read(HIST / "audit_acceptance.json")
    if accepted["gate"] != "passed" or accepted["panel_sha256"] != digest(panel):
        raise ValueError("Historical panel does not match the accepted panel")
    return manifest["artifacts_sha256"]


def fit_pooled(train, validation, fields, config):
    """Fit the frozen historical model with a sparse company-intercept matrix."""
    weights = daily_weights(train)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    raw = imputer.fit_transform(train[fields])
    scaler = StandardScaler().fit(raw, sample_weight=weights)
    encoder = OneHotEncoder(handle_unknown="ignore").fit(train[["code"]])

    def design(rows, numeric):
        return hstack([csr_matrix(numeric), encoder.transform(rows[["code"]])], format="csr")

    model = LogisticRegression(C=config["regularization_C"], l1_ratio=0.0, solver="lbfgs",
                               max_iter=3000, tol=1e-7, random_state=config["seed"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(design(train, scaler.transform(raw)), train.actual, sample_weight=weights)
    return model.predict_proba(design(validation, scaler.transform(imputer.transform(validation[fields]))))[:, 1]


def calendar(era):
    path, start, end = CALENDARS[era]
    dates = pd.DatetimeIndex(pd.read_csv(path, parse_dates=["date"]).date).sort_values()
    if dates.has_duplicates:
        raise ValueError(f"Duplicate trading session in {era}")
    return dates[(dates >= start) & (dates <= end)]


def make_heat(panel, config, calendars):
    """Reuse the frozen five-session rate and disjoint 60-session median."""
    frames = []
    for era, rows in panel.groupby("era", sort=False):
        dates = calendars[era]
        if not rows.date.isin(dates).all():
            raise ValueError(f"Dates not in {era} calendar")
        source = rows.rename(columns={"observed_hours": "hours"})
        heat = sentiment_features(source, dates, config)[["date", "code", "heat"]]
        frames.append(heat.assign(era=era))
    result = panel.merge(pd.concat(frames, ignore_index=True),
                         on=["era", "code", "date"], how="left", validate="one_to_one")
    result = result.sort_values(["era", "code", "date"]).reset_index(drop=True)
    groups = result.groupby(["era", "code", "sector"], sort=False)
    result["prior_heat"] = groups.heat.shift()
    result["prior_date"] = groups.date.shift()
    position = {era: pd.Series(np.arange(len(dates)), index=dates) for era, dates in calendars.items()}
    for era, rows in result.groupby("era", sort=False):
        days = position[era]
        gap = rows.date.map(days) - rows.prior_date.map(days)
        result.loc[rows.index[gap.ne(1)], "prior_heat"] = np.nan
    result["heat_rise_missing"] = (result.heat.isna() | result.prior_heat.isna()).astype("int8")
    return result


def fold_data(panel, horizon, spec, quantile):
    cutoff, end = map(pd.Timestamp, [spec["train_end"], spec["evaluation_end"]])
    data = panel.loc[panel[f"eligible_{horizon}"]].rename(columns={
        f"target_{horizon}": "actual", f"label_end_date_{horizon}": "label_end_date"})
    train = data[data.date.le(cutoff) & data.label_end_date.le(cutoff)].copy()
    test = data[data.date.gt(cutoff) & data.date.le(end) & data.label_end_date.le(end)].copy()
    if train.empty or test.empty or not train.label_end_date.max() < test.date.min():
        raise ValueError(f"Invalid temporal split for {spec['name']} h={horizon}")
    pool = train.heat.dropna()
    if pool.empty:
        raise ValueError("Cannot fit a training heat threshold")
    threshold = float(pool.quantile(quantile))
    for rows in [train, test]:
        available = rows.heat_rise_missing.eq(0)
        entered = (rows.heat.gt(threshold) & rows.prior_heat.le(threshold)).astype(float)
        rows["heat_rise_event"] = entered.where(available)
    return train, test, threshold, len(pool)


def predict(panel, config, state, existing):
    predictions, splits, coverage = [], [], []
    common = config["market"] + config["control"]
    arms = {"A0": common,
            "ab_activity": common + ["log_post_rate"],
            "ab_relative_heat": common + ["post_heat_20"],
            "ab_heat_event": common + ["heat_rise_event"],
            "E": common + ["log_post_rate", "post_heat_20"]}
    arms.update(s_level=arms["E"] + ["net_sentiment"], s_change=arms["E"] + ["sentiment_change_5"],
                s_combined=arms["E"] + ["net_sentiment", "sentiment_change_5"])
    for spec in read(FOLDS)["folds"]:
        fold = spec["name"]
        for h in config["horizons"]:
            train, test, threshold, pool_size = fold_data(panel, h, spec, state["heat_quantile"])
            cols = ["code", "sector", "date", "label_end_date", "actual"]
            ref = existing.loc[existing.fold.eq(fold) & existing.horizon.eq(h), cols]
            order = ["date", "code", "sector"]
            pd.testing.assert_frame_equal(test[cols].sort_values(order).reset_index(drop=True),
                                          ref.sort_values(order).reset_index(drop=True), check_dtype=False)
            result = test[cols + ["heat", "prior_heat", "heat_rise_event", "heat_rise_missing"]].copy()
            result = result.assign(fold=fold, horizon=h)
            for name, fields in arms.items():
                result[name] = fit_pooled(train, test, fields, config)
            features = ["heat", "heat_rise_event", "log_post_rate", "post_heat_20",
                        "net_sentiment", "sentiment_change_5"]
            for split, rows in [("train", train), ("evaluation", test)]:
                entries = []
                for (era, sector), grp in rows.groupby(["era", "sector"], observed=True):
                    entries.append(dict(era=era, sector=sector, rows=len(grp),
                                        event_positive=int(grp.heat_rise_event.eq(1).sum()),
                                        event_known_non_entry=int(grp.heat_rise_event.eq(0).sum()),
                                        **{f"missing_{f}": int(grp[f].isna().sum()) for f in features}))
                coverage.extend(dict(fold=fold, horizon=h, split=split, **entry) for entry in entries)
            splits.append(dict(fold=fold, horizon=h, train_end=spec["train_end"],
                               eval_end=spec["evaluation_end"], last_training_label=str(train.label_end_date.max().date()),
                               first_evaluation=str(test.date.min().date()), last_evaluation_label=str(test.label_end_date.max().date()),
                               train_rows=len(train), evaluation_rows=len(test), train_days=train.date.nunique(),
                               evaluation_days=test.date.nunique(), threshold=threshold, threshold_rows=pool_size))
            predictions.append(result)
            print(f"{fold} h={h}: {len(train):,} train, {len(test):,} evaluation, hot > {threshold:.6f}", flush=True)
    data = pd.concat(predictions, ignore_index=True)
    if data.duplicated(["horizon", *KEY]).any() or not data[list(arms)].apply(lambda x: x.between(0, 1)).all().all():
        raise ValueError("Invalid predictions")
    return data, pd.DataFrame(splits), pd.DataFrame(coverage)


def scopes(frame):
    for period, part in [("all", frame), *frame.groupby("fold")]:
        yield period, "industry_macro", part
        yield period, "company_day", part
        for sector, rows in part.groupby("sector"):
            yield period, str(sector), rows


def weights(rows, scope):
    if scope == "company_day":
        return np.full(len(rows), 1 / len(rows))
    by_day = rows.groupby(["sector", "date"]).date.transform("size")
    dates = rows.groupby("sector").date.nunique()
    return (1 / (by_day * rows.sector.map(dates) * len(dates))).to_numpy()


def metrics(rows, name, w):
    p, y = rows[name].to_numpy(), rows.actual.to_numpy()
    pred = p >= THRESHOLD
    bins = np.minimum((p * 10).astype(int), 9)
    calibration = []
    for b in np.unique(bins):
        pick = bins == b
        calibration.append(dict(bin=int(b), bin_rows=int(pick.sum()), weight=float(w[pick].sum()),
                                mean_probability=float(np.average(p[pick], weights=w[pick])),
                                observed_up=float(np.average(y[pick], weights=w[pick]))))
    by_class = [np.average((pred == y)[y == yclass], weights=w[y == yclass])
                for yclass in [0, 1] if (y == yclass).any()]
    balanced = float(np.mean(by_class)) if len(by_class) == 2 else np.nan
    return dict(brier=float(np.average((p-y)**2, weights=w)), accuracy=float(np.average(pred==y, weights=w)),
                balanced_accuracy=balanced, up_rate=float(np.average(y, weights=w)),
                mean_probability=float(np.average(p, weights=w)),
                calibration_ece=sum(c["weight"] * abs(c["mean_probability"] - c["observed_up"]) for c in calibration)), calibration


def effects(rows, scope, base, arm, block, seed, repetitions):
    losses = rows[["fold", "date", "sector"]].copy()
    losses["b"] = (rows[base] - rows.actual)**2
    losses["a"] = (rows[arm] - rows.actual)**2
    if scope == "company_day":
        daily = losses.groupby(["fold", "date"])[["b", "a"]].sum()
        n = losses.groupby(["fold", "date"]).size().to_numpy()
    else:
        daily = losses.groupby(["fold", "date", "sector"])[["b", "a"]].mean()
        wide = daily.b.unstack()
        if wide.isna().any().any():
            raise ValueError("Missing industry-date cell in primary equal-weight score")
        daily = daily.groupby(["fold", "date"]).mean()
        n = np.ones(len(daily))
    b, a = daily.b.to_numpy(), daily.a.to_numpy()
    draws = bootstrap_indices(daily.index.get_level_values("fold"), repetitions, block, seed)
    diff = b - a
    d = diff[draws].sum(axis=1)
    lo, hi = np.quantile(d/n[draws].sum(axis=1), [.025, .975])
    rlo, rhi = np.quantile(d/b[draws].sum(axis=1)*100, [.025, .975])
    return dict(base_brier=b.sum()/n.sum(), arm_brier=a.sum()/n.sum(), delta=diff.sum()/n.sum(),
                relative_pct=diff.sum()/b.sum()*100, delta_lo=lo, delta_hi=hi, relative_lo=rlo, relative_hi=rhi)


def reports(frame, baseline, arms, config):
    out, cal, comparisons = [], [], []
    for h, horizon in frame.groupby("horizon"):
        for period, scope, rows in scopes(horizon):
            keys = dict(horizon=h, period=period, scope=scope, rows=len(rows),
                        companies=rows.code.nunique(), days=rows.date.nunique())
            w = weights(rows, scope)
            for name in [baseline, *arms]:
                summary, bins = metrics(rows, name, w)
                out.append(dict(**keys, arm=name, **summary))
                cal.extend(dict(**keys, arm=name, **item) for item in bins)
            for arm in arms:
                for block in config["blocks"]:
                    outcome = effects(rows, scope, baseline, arm, block, config["seed"], config["repetitions"])
                    comparisons.append(dict(**keys, baseline=baseline, arm=arm, block=block, **outcome))
    return pd.DataFrame(out), pd.DataFrame(cal), pd.DataFrame(comparisons)


def decisions(effects_df, primary_arm, config):
    frame = effects_df[effects_df.arm.eq(primary_arm) & effects_df.block.eq(config["blocks"][0])]
    decisions = []
    for horizon, rows in frame.groupby("horizon"):
        overall = rows[rows.period.eq("all") & rows.scope.eq("industry_macro")].iloc[0]
        positive_industries = rows[rows.period.eq("all") & rows.scope.isin(config["sectors"])].relative_pct.gt(0).sum()
        positive_quarters = rows[rows.period.ne("all") & rows.scope.eq("industry_macro")].relative_pct.gt(0).sum()
        rule = config["minimum_improvement_pct"]
        if overall.relative_hi < rule:
            conclusion = "excludes_material_gain"
        elif (overall.relative_pct >= rule and overall.relative_lo > 0 and positive_industries >= 2
              and positive_quarters >= 4):
            conclusion = "meets_initial_material_gain_rule"
        else:
            conclusion = "material_gain_unresolved"
        decisions.append(dict(**overall.to_dict(), primary=bool(horizon == config["primary_horizon"]),
                              positive_industries=int(positive_industries), positive_quarters=int(positive_quarters),
                              direction="positive" if overall.relative_lo > 0 else
                              "negative" if overall.relative_hi < 0 else "uncertain", conclusion=conclusion))
    return decisions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="v1")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("Invalid run identifier")
    paths = {name: ROOT / "outputs" / f"{name}_decomposition_{args.run_id}" for name in GROUPS}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError("Choose a new run identifier")
    hashes = verify_inputs()
    config, state = read(CONFIG), read(STATE)
    panel = pd.read_parquet(HIST / "company_days_candidate.parquet")
    if panel.duplicated(["code", "date"]).any() or set(panel.sector) != set(config["sectors"]):
        raise ValueError("The accepted panel does not satisfy the frozen boundaries")
    fixed = pd.read_parquet(HIST / "stage2_paired_predictions.parquet")
    fixed = fixed[fixed.window.eq("all_available") & fixed.structure.eq("pooled")]
    heat = make_heat(panel, state, {era: calendar(era) for era in CALENDARS})
    predictions, splits, coverage = predict(heat, config, state, fixed)
    mappings = {"attention": {"B": "ab_activity", "C": "ab_relative_heat", "D": "ab_heat_event", "E": "E"},
                "sentiment": {"A_attention": "E", "B": "s_level", "C": "s_change", "D": "s_combined"}}
    rev = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    for name, path in paths.items():
        path.mkdir(exist_ok=False)
        mapping = mappings[name]
        base, arms = GROUPS[name]
        cols = ["horizon", *KEY, "label_end_date", "actual", "heat", "prior_heat",
                "heat_rise_event", "heat_rise_missing"]
        order = [base, *arms]
        rows = predictions[cols + [mapping.get(c, c) for c in order]].rename(
            columns={source: arm for arm, source in mapping.items()})
        rows.to_parquet(path / "paired_predictions.parquet", index=False)
        table(path / "train_splits.csv", splits)
        table(path / "missing_coverage.csv", coverage)
        scored = reports(rows, base, arms, config)
        table(path / "metrics.csv", scored[0])
        table(path / "calibration.csv", scored[1])
        table(path / "paired_effects.csv", scored[2])
        write(path / "decision.json", decisions(scored[2], config["primary_arms"][name], config))
        write(path / "frozen_config.json", config)
        write(path / "run_manifest.json", {
            "code_commit": rev, "code_sha256": digest(Path(__file__)),
            "inputs": config["input_sha256"], "frozen_config_sha256": digest(CONFIG),
            "historical_artifacts_sha256": hashes,
            "python": platform.python_version(),
            "packages": {p: version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn", "pyarrow"]},
            "outputs": {p.name: digest(p) for p in sorted(path.iterdir())},
            "evaluation": "historical_retrospective",
        })


if __name__ == "__main__":
    main()
