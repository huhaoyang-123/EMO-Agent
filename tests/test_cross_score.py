import numpy as np
import pandas as pd

from emo_agent.cross_score import summaries, verdict


def config():
    return {
        "sectors": {"x": "X", "y": "Y", "z": "Z"},
        "attention_bands": ["low", "medium", "high"],
        "threshold": 0.5,
        "bootstrap_repetitions": 12,
        "bootstrap_block_length": 2,
        "interval_quantiles": [0.025, 0.975],
        "seed": 42,
        "primary_horizon": 5,
        "minimum_positive_sectors": 2,
        "minimum_positive_quarters": 4,
    }


def test_equal_sector_weight_with_unequal_company_counts():
    observations = []
    for sector, size, probability in [("x", 1, .50), ("y", 3, .60), ("z", 7, .80)]:
        for day in ["2025-01-02", "2025-01-03"]:
            for _ in range(size):
                observations.append(dict(fold="2025Q1", date=day, sector=sector, horizon=5, code=str(len(observations)),
                                         actual=1, attention_band="low", prior=.50, A=.50, B=.50, C=probability))
    scores = summaries(pd.DataFrame(observations), config())
    total = scores.query("sector == 'total' & band == 'all' & quarter == 'all'").iloc[0]
    expected = .25 - np.mean([.25, .16, .04])
    np.testing.assert_allclose([total.gain_C_vs_B, total.low_C_vs_B, total.high_C_vs_B], expected)


def test_verdict_uses_primary_horizon_and_distinguishes_conditional_clue():
    rows = []
    for band, gains in [("all", [.005, -.001, -.002]), ("low", [.005, .001, -.002])]:
        for sector, gain in zip(["x", "y", "z"], gains, strict=True):
            rows.append(dict(horizon=5, band=band, quarter="all", sector=sector, gain_C_vs_B=gain))
        rows.extend(dict(horizon=5, band=band, quarter=f"q{i}", sector="total",
                         gain_C_vs_B=.001 if i < 4 else -.001) for i in range(6))
    rows.extend([dict(horizon=5, band="all", quarter="all", sector="total", gain_C_vs_B=.001, low_C_vs_B=-.001),
                 dict(horizon=5, band="all", quarter="all", sector="without_x", gain_C_vs_B=-.0015)])
    frame = pd.DataFrame(rows)
    result = verdict(frame, config())
    assert result["action"] == "independent_validation"
    assert not result["conditions"]["positive_without_best"]
    assert result["attention"]["low"]["passes"]
    assert verdict(frame[frame.band.eq("all")], config())["action"] == "stop"
