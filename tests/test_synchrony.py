import numpy as np
import pandas as pd
import pytest

from emo_agent.synchrony import describe_day, pair_events, pair_paths


def thresholds():
    return dict(minimum_company_observations=20,minimum_company_coverage=.8,broad_heat_share=.35,
                aligned_share_among_hot=.60,aligned_share_all=.20,mixed_min_each=.10)


def sample(n,hot,bull,bear):
    return pd.DataFrame({"hot":np.arange(n)<hot,"bullish":np.arange(n)<bull,
                         "bearish":(np.arange(n)>=bull) & (np.arange(n)<bull+bear)})


def test_broad_consensus_requires_breadth_direction_and_coverage():
    assert describe_day(sample(30,20,15,1),30,thresholds())["state"]=="bullish_sync"
    assert describe_day(sample(30,20,8,8),30,thresholds())["state"]=="mixed"
    assert describe_day(sample(30,9,9,0),30,thresholds())["state"]=="ordinary"
    assert describe_day(sample(30,20,15,1),40,thresholds())["state"]=="uncertain"


def test_match_obeys_date_gap_sector_and_direction():
    frame = pd.DataFrame({
        "entry":True,"state":["bearish_sync","mixed","mixed","mixed"],
        "date":pd.to_datetime(["2020-01-02","2020-01-08","2020-02-13","2020-03-01"]),
        "position":[0,4,26,36],"sector":["X","X","X","Y"],"vintage":"early","halfyear":"2020H1",
        "retained":True,"heat_share":.45,"past_relative":0.,"past_benchmark":0.,"volatility":.02,
        "raw_0":0.,"raw_1":[-.05,0,-.02,0],"relative_0":0.,"relative_1":[-.04,0,-.01,0],
    })
    config = dict(minimum_event_gap=20,max_heat_difference=.10,max_relative_return_difference=.02,
                  max_benchmark_return_difference=.02,max_volatility_difference=.01,previous=0,forward=1)
    pairs = pair_events(frame,config)
    assert pairs.control_id.tolist()==[2]
    curve = pair_paths(frame,pairs,config)
    result = curve.query("day==1 and series=='relative'").iloc[0]
    assert result.difference==pytest.approx(.03)
