import numpy as np
import pandas as pd
import pytest

from emo_agent.state_experiment import assign_states, core_contrast, score
from emo_agent.state_returns import outcome_fields, peer_returns, sentiment_features


def test_peer_return_uses_dated_members_without_target():
    clock = pd.bdate_range("2025-01-02",periods=3,name="date")
    totals = pd.DataFrame({"sum":[.12,.08,.04],"count":[3,1,1],"size":[3,3,2]},index=clock)
    company = pd.DataFrame({"date":clock[:2],"daily":[.06,.08]})
    actual = peer_returns(totals,company,clock,.5)
    np.testing.assert_allclose(actual,[.03,np.nan,.04],equal_nan=True)


def test_forward_benchmark_uses_exact_market_dates_and_leaves_tail_missing():
    clock = pd.bdate_range("2025-01-02", periods=25, name="date")
    price = pd.Series(np.arange(25) + 100, index=clock)
    daily = pd.Series(.01, index=clock)
    daily.iloc[0] = .99
    labels = outcome_fields(price, daily, daily, 20)
    assert labels.iloc[0].label_end == clock[20]
    assert labels.iloc[0].target == pytest.approx(.20 - (1.01**20 - 1))
    assert labels.iloc[-20:].target.isna().all()


def test_state_history_excludes_recent_window_and_future_days():
    clock = pd.bdate_range("2025-01-02", periods=9, name="date")
    rows = pd.DataFrame({"date":clock, "code":"000001", "posts": [10]*4+[50]*5,
                         "pos":[2]*4+[40]*5, "neg":1, "hours":5, "expected_hours":5})
    config = {"state_days":2, "history_days":3, "minimum_state_days":2,
              "minimum_history_days":3, "minimum_posts":20}
    state = sentiment_features(rows,clock,config)
    assert state.iloc[5].heat == pytest.approx(np.log1p(10)-np.log1p(2))
    assert state.iloc[5].direction == pytest.approx(.78-.1)
    rows.loc[6:,["posts","hours"]] = np.nan
    pd.testing.assert_frame_equal(state.iloc[:6], sentiment_features(rows,clock,config).iloc[:6])


def test_common_date_bootstrap_and_empty_matched_group():
    state = pd.DataFrame({"heat":[1,2,2], "direction":[-1,0,1]})
    assert assign_states(state,1.5,[-.2,.2]).tolist() == ["ordinary_bearish","hot_normal","hot_bullish"]
    data = pd.DataFrame({"fold":["2025Q1"]*3,"date":pd.bdate_range("2025-01-02", periods=3),
                         "sector":["x","x","y"],"target":[1.,1.,1.],"A":[0.,0.,0.],
                         "B":[0.,0.,1.],"C":[1.,1.,1.],"D":[1.,1.,1.],
                         "eligible":True,"state":"hot_bullish","return_stratum":1})
    config = {"bootstrap_repetitions":10,"bootstrap_block_days":2,"seed":42}
    totals = score(data,config).query("fold=='all' and sector=='total' and baseline=='A' and candidate=='B'")
    assert totals.iloc[0].gain == pytest.approx(.5)
    assert core_contrast(data,config,company=True).empty
    assert core_contrast(data,config,company=False).empty
