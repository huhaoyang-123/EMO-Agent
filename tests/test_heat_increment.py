import numpy as np
import pandas as pd
import pytest

from emo_agent.heat_increment import fit_walk_forward, matched_diagnostic, relative_return, volume_surprise


def test_segment_excludes_event_day_and_compounds_separate_benchmark():
    paths = pd.DataFrame({"raw_-5": [-.10], "relative_-5": [-.06],
                          "raw_-1": [-.05], "relative_-1": [-.03],
                          "raw_0": [0.], "relative_0": [0.]})
    assert relative_return(paths,-5,-1).iloc[0] == pytest.approx(.95/.9-.98/.96)
    assert relative_return(paths,-1,0).iloc[0] == pytest.approx(1/.95-1/.98)


def test_volume_baseline_uses_previous_sessions_only():
    calendar = pd.bdate_range("2025-01-02",periods=5,name="date")
    prices = pd.DataFrame({"date":calendar,"code":"000001","Dnshrtrd":[100,100,100,500,99999]})
    result = volume_surprise(prices,calendar,{"volume_history":3,"minimum_volume_days":3})
    assert result.volume_shock.iloc[:3].isna().all()
    assert result.volume_shock.iloc[3] == pytest.approx(np.log(501)-np.log(101))


def test_common_support_keeps_rows_fixed_but_changes_matched_weights():
    frame = pd.DataFrame({
        "date":"2025-01-02","fold":"2025Q1","sector":"x","trend":0,"volatility":0,
        "pre5":1,"event_bin":[1,1,2,2,2],"previous_bin":1,"volume_bin":[1,1,0,0,1],
        "volume_shock":1.,"has_controls":True,"heat_case":["rise","ordinary","rise","ordinary","rise"],
        "early":[.01,.02,.04,.02,-.5],
    })
    rows,counts,_ = matched_diagnostic(frame,frame,{},resample=False)
    assert counts.set_index("model").rows.to_dict()=={"strict":5,"strict_common":4,"timing_common":4,"volume_common":4}
    assert rows.query("model=='volume_common' and sector=='total'").iloc[0].difference==pytest.approx(.005)


def test_walk_forward_ignores_future_path_columns_and_unmatured_labels():
    dates = pd.bdate_range("2025-01-02",periods=18)
    rows = pd.DataFrame({
        "date":dates[[0,1,2,7,10,11]],"code":"000001","sector":"x",
        "fold":["Q1"]*4+["Q2"]*2,"arm":["rise","ordinary"]*3,
        "past_relative_20":[0,.01,.02,.03,.02,.01],
        "volatility_20":.01,"past5":.01,"past4":.02,"event_return":-.01,
        "volume_shock":.1,"relative_20":0.,"early":[.02,.01,0,.04,.02,.03],
    })
    cutoff = dates[8].strftime("%Y-%m-%d")
    folds = [{"name":"Q1"},{"name":"Q2","train_end":cutoff}]
    config = {"horizon":5,"ridge_alpha":1}
    baseline,audit = fit_walk_forward(rows,folds,dates,config)
    rows["relative_20"] = 999.
    rows.loc[rows.date==dates[7],"early"] = 999.
    alternate,_ = fit_walk_forward(rows,folds,dates,config)
    pd.testing.assert_frame_equal(baseline,alternate)
    assert audit.iloc[0].training_rows==3
