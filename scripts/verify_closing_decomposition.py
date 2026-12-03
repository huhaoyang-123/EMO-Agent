"""Independent check of the two frozen 5-day comparisons from saved probabilities."""
import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from emo_agent.closure import CONFIG, HIST, ROOT, digest, read, verify_inputs, write


def score(rows, reference, alternative, length, config):
    keyed = rows.assign(loss0=(rows[reference] - rows.actual)**2,
                        loss1=(rows[alternative] - rows.actual)**2)
    days = keyed.pivot_table(index=["fold", "date"], columns="sector",
                             values=["loss0", "loss1"], aggfunc="mean")
    if days.isna().any().any():
        raise ValueError("Industry dates do not match")
    b = days["loss0"].mean(axis=1)
    a = days["loss1"].mean(axis=1)
    random = np.random.default_rng(config["seed"])
    totals = np.zeros((config["repetitions"], 2))
    for _, fold in days.groupby(level=0, sort=False):
        bases = b.loc[fold.index].to_numpy()
        alternatives = a.loc[fold.index].to_numpy()
        starts = random.integers(0, len(fold), size=(len(totals), math.ceil(len(fold) / length)))
        for trial, choices in enumerate(starts):
            indices = [(start + step) % len(fold) for start in choices for step in range(length)][:len(fold)]
            totals[trial] += [bases[indices].sum(), alternatives[indices].sum()]
    pair_loss = totals[:, 0] - totals[:, 1]
    delta = np.quantile(pair_loss / len(days), [0.025, 0.975])
    relative = np.quantile(100 * pair_loss / totals[:, 0], [0.025, 0.975])
    return {"base_brier": b.mean(), "arm_brier": a.mean(), "delta": b.mean() - a.mean(),
            "relative_pct": (b.mean() - a.mean()) / b.mean() * 100,
            "delta_lo": delta[0], "delta_hi": delta[1], "relative_lo": relative[0], "relative_hi": relative[1]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="v1")
    args = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        p.error("Invalid run identifier")
    verify_inputs()
    config = read(CONFIG)
    all_predictions = []
    verified = []
    for name, base, arm in [("attention", "A0", "E"), ("sentiment", "A_attention", "D")]:
        run = ROOT / "outputs" / f"{name}_decomposition_{args.run_id}"
        manifest_path = run / "run_manifest.json"
        manifest = read(manifest_path)
        for file, expected in manifest["outputs"].items():
            if digest(run / file) != expected:
                raise ValueError(f"Output hash mismatch: {file}")
        predictions = pd.read_parquet(run / "paired_predictions.parquet")
        all_predictions.append(predictions)
        keys = ["fold", "horizon", "date", "code", "sector", "actual", "label_end_date"]
        old = pd.read_parquet(HIST / "stage2_paired_predictions.parquet")
        old = old[old.window.eq("all_available") & old.structure.eq("pooled")]
        pd.testing.assert_frame_equal(predictions[keys].sort_values(keys).reset_index(drop=True),
                                      old[keys].sort_values(keys).reset_index(drop=True),
                                      check_dtype=False)
        splits = pd.read_csv(run / "train_splits.csv")
        assert splits.last_training_label.le(splits.train_end).all()
        assert splits.last_evaluation_label.le(splits.eval_end).all()
        missing = predictions.heat_rise_missing.eq(1)
        assert predictions.heat_rise_event.isna().equals(missing)
        assert set(predictions.heat_rise_event.dropna()) == {0, 1}
        effects = pd.read_csv(run / "paired_effects.csv")
        results = []
        for horizon, rows in predictions.groupby("horizon"):
            for length in config["blocks"]:
                actual = score(rows, base, arm, length, config)
                mask = (effects.horizon.eq(horizon) & effects.period.eq("all")
                        & effects.scope.eq("industry_macro") & effects.arm.eq(arm)
                        & effects.block.eq(length))
                row = effects.loc[mask]
                assert len(row) == 1
                for k, v in actual.items():
                    np.testing.assert_allclose(v, row.iloc[0][k], rtol=0, atol=1e-12)
                results.append(dict(horizon=horizon, block=length, **actual))
        print(name, results, flush=True)
        verified.append((run, manifest, results))
    pd.testing.assert_series_equal(all_predictions[0].E, all_predictions[1].A_attention, check_names=False)
    for run, manifest, results in verified:
        manifest["verification_code_sha256"] = digest(Path(__file__))
        write(run / "independent_verification.json", {
            "passed": True, "forecast_keys_match_audited_prior_panel": True,
            "event_missing_matches_mask": True, "comparisons": results,
        })
        manifest["outputs"]["independent_verification.json"] = digest(run / "independent_verification.json")
        write(run / "run_manifest.json", manifest)
    print("Independent rescoring and shared reference verified.", flush=True)


if __name__ == "__main__":
    main()
