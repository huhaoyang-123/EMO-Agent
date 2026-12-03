import numpy as np
import pandas as pd

from emo_agent.closure import CONFIG, STATE, fit_pooled, fold_data, make_heat, read


def fixture():
    dates = pd.bdate_range("2023-01-02", periods=160)
    early, recent = dates[:80], dates[80:]
    panel = pd.DataFrame({"date": dates, "era": ["early"] * 80 + ["recent"] * 80,
                          "code": "000001", "sector": "280000", "posts": 24.0,
                          "pos": 10., "neg": 8., "observed_hours": 12., "expected_hours": 12.,
                          "eligible_1": True, "target_1": np.arange(160) % 2,
                          "label_end_date_1": pd.Series(dates).shift(-1)})
    return panel, {"early": early, "recent": recent}


def test_heat_window_is_separate_and_future_data_does_not_change_history():
    panel, calendars = fixture()
    cfg = read(STATE)
    original = make_heat(panel, cfg, calendars)
    changed = panel.copy()
    changed.loc[changed.index >= 147, "posts"] = 720
    updated = make_heat(changed, cfg, calendars)
    pd.testing.assert_frame_equal(original.iloc[:147], updated.iloc[:147])
    assert original.loc[:43, "heat"].isna().all()
    assert original.loc[80:123, "heat"].isna().all()
    assert original.loc[124, "heat"] == 0
    assert original.loc[124, "heat_rise_missing"] == 1


def test_gap_and_missing_prior_are_unknown():
    panel, calendars = fixture()
    result = make_heat(panel.drop(index=135), read(STATE), calendars)
    day = calendars["recent"][56]
    row = result[result.date.eq(day)].iloc[0]
    assert np.isfinite(row.heat)
    assert row.heat_rise_missing == 1 and np.isnan(row.prior_heat)
    panel.loc[131:134, "observed_hours"] = 0
    result = make_heat(panel, read(STATE), calendars)
    assert result.loc[135, "heat_rise_missing"] == 1


def test_fold_threshold_is_training_only_and_entry_can_repeat():
    panel, _ = fixture()
    panel["heat"] = 1.0
    panel.loc[100:105, "heat"] = [0, 2, 2, 0, 2, 2]
    panel["prior_heat"] = panel.heat.shift()
    panel.loc[105, "prior_heat"] = np.nan
    panel["heat_rise_missing"] = panel.prior_heat.isna().astype(int)
    spec = {"name": "test", "train_end": str(panel.date[100].date()), "evaluation_end": str(panel.date[110].date())}
    train, test, threshold, pool = fold_data(panel, 1, spec, .75)
    assert threshold == 1 and pool == 100
    assert list(test.loc[101:104, "heat_rise_event"]) == [1, 0, 0, 1]
    assert np.isnan(test.loc[105, "heat_rise_event"])
    assert train.label_end_date.max() <= panel.date[100]
    assert test.label_end_date.max() <= panel.date[110]


def test_future_data_does_not_change_earlier_probabilities():
    panel, calendars = fixture()
    cfg = read(STATE)
    spec = {"name": "test", "train_end": str(panel.date[137].date()), "evaluation_end": str(panel.date[156].date())}
    panel.loc[124:132, "posts"] *= 4
    changed = panel.copy()
    changed.loc[changed.index >= 149, ["posts", "target_1"]] = [720, 1]
    first = fold_data(make_heat(panel, cfg, calendars), 1, spec, .75)
    second = fold_data(make_heat(changed, cfg, calendars), 1, spec, .75)
    assert first[2:] == second[2:]
    fields = ["heat_rise_event", "heat_rise_missing"]
    config = read(CONFIG)
    before, after = [fit_pooled(a, b, fields, config) for a, b, *_ in [first, second]]
    np.testing.assert_array_equal(before[first[1].index < 149], after[second[1].index < 149])


def test_calibration_retains_scope_rows_and_bin_rows():
    from emo_agent.closure import reports

    rows = pd.DataFrame({"horizon": [1, 1], "fold": ["2025Q1"] * 2,
                         "sector": ["280000"] * 2, "code": ["000001"] * 2,
                         "date": pd.bdate_range("2025-01-02", periods=2),
                         "actual": [1, 0], "base": [.6, .4], "candidate": [.8, .3]})
    config = {**read(CONFIG), "repetitions": 5}
    _, calibration, comparison = reports(rows, "base", ["candidate"], config)
    assert calibration.rows.eq(2).all()
    assert calibration.bin_rows.eq(1).all()
    assert comparison.delta.gt(0).all()
