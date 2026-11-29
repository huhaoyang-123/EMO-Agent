import numpy as np
import pandas as pd
import pytest

from emo_agent.state_paths import aggregate, matching_table, windows


def test_anchored_path_and_late_interval_return():
    clock = pd.bdate_range("2025-01-02", periods=6)
    price = pd.Series([80,100,110,121,100,101],index=clock)
    ref = pd.Series([.99,0,.02,.02,0,0],index=clock)
    config = {"previous":1,"forward":4,"early":2}
    result = windows(clock,clock[[1,2]],price,ref,config)
    assert result.index.tolist() == [clock[1]]
    assert result.iloc[0].raw_0 == 0
    assert result.iloc[0].relative_0 == 0
    assert result.iloc[0].early == pytest.approx(.21-(1.02**2-1))
    assert result.iloc[0].late == pytest.approx(101/121-1)
    assert result.iloc[0].max_drawdown == pytest.approx(1-100/121)


def test_internal_missing_price_excludes_window():
    clock = pd.bdate_range("2025-01-02",periods=6)
    price = pd.Series([80,100,np.nan,121,100,101],index=clock)
    ref = pd.Series(0.,index=clock)
    assert windows(clock,clock[[1]],price,ref,{"previous":1,"forward":4,"early":2}).empty


def test_company_matching_and_industry_date_pairing():
    data = pd.DataFrame({
        "fold":"2025Q1","sector":"x", "date":pd.to_datetime(["2025-01-02","2025-01-02","2025-01-03"]),
        "has_controls":True,"trend":0,"volatility":0,"heat_case":["rise","ordinary","rise"],"early":[.02,.01,.06],
    })
    config = {"bootstrap_repetitions":15,"bootstrap_block_days":2,"seed":42}
    for company,expected in [(True,.01),(False,.03)]:
        rows,daily,strata,arms = matching_table(data,"heat",company,["early"])
        assert len(rows) == (2 if company else 3)
        results = aggregate(daily,strata,arms,data,config,company,["early"])
        overall = results.query("fold=='all' and sector=='total'").iloc[0]
        assert overall.difference == pytest.approx(expected)
