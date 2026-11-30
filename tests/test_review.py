"""Regression checks for snapshot integrity and historical coverage semantics."""
from hashlib import sha256
import json

import pandas as pd
import pytest

from emo_agent.analysis.loader import DataError
from emo_agent.analysis.review import DATASETS, PANEL, RUN_ID, load_review_snapshot, screen


@pytest.fixture
def snapshot_files(tmp_path):
    out = tmp_path / "outputs" / RUN_ID
    out.mkdir(parents=True)
    rows = [
        ("early", "480000", "2021-07-28", "uncertain", False),
        ("early", "480000", "2021-07-29", "bearish_sync", True),
        ("early", "480000", "2021-07-30", "bearish_sync", False),
        ("late", "480000", "2025-01-02", "ordinary", False),
        ("late", "931723", "2025-01-02", "broad_unspecified", True),
    ]
    data = pd.DataFrame(rows, columns=DATASETS[PANEL][:5]).reindex(columns=DATASETS[PANEL])
    panel = out / PANEL
    data.to_csv(panel, index=False)
    configs = tmp_path / "configs"
    configs.mkdir()
    hashes = dict.fromkeys(DATASETS, "")
    hashes[PANEL] = sha256(panel.read_bytes()).hexdigest()
    (configs / "review_snapshot_v1.json").write_text(json.dumps(hashes), encoding="utf-8")
    return tmp_path, panel


def test_coverage_states_and_ongoing_event(snapshot_files):
    snapshot = load_review_snapshot(snapshot_files[0])
    result = screen(snapshot, "2021-07-28", "2021-07-30", "480000")
    early, late = result["coverage"]
    assert (early["trading_days"], early["eligible_days"], early["sync_days"], early["sync_entries"]) == (3, 2, 2, 1)
    assert [r["date"] for r in result["results"]] == ["2021-07-29"]
    assert late["actual"] is None
    assert screen(snapshot, "2021-07-30", "2021-07-30")["results"] == []
    no_data = screen(snapshot, "2023-01-01", "2024-12-31")
    no_hit = screen(snapshot, "2025-01-01", "2025-01-31", "931723")
    assert all(row["actual"] is None for row in no_data["coverage"])
    assert no_hit["coverage"][0]["eligible_days"] == no_hit["coverage"][0]["broad_days"] == 1
    assert no_data["results"] == no_hit["results"] == []
    assert "没有合格观测" in " ".join(no_data["warnings"])
    assert "没有合格观测" not in " ".join(no_hit["warnings"])
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError, match="有效日期"):
        screen(snapshot, "2025-02-30", "2025-12-31")


def test_missing_or_changed_panel_is_rejected(snapshot_files):
    root, panel = snapshot_files
    raw = panel.read_bytes()
    panel.write_bytes(raw + b"\n")
    with pytest.raises(DataError, match="不一致"):
        load_review_snapshot(root)
    panel.unlink()
    with pytest.raises(DataError, match="缺少"):
        load_review_snapshot(root)
