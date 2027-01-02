"""Synthetic checks for the score audit. No private assets required."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_e_ranking as audit
from test_audit_e_runs import synthetic


@pytest.fixture
def experiment(tmp_path, synthetic, monkeypatch):
    plan, part, data, times, inputs = synthetic
    held, weights, rows, pair = inputs
    prior = audit.previous.replay(plan, part, data, times, inputs)
    record = {**prior, "split_seed": 100, "plan_sha256": "old"}
    roster = sorted(prior["by_actual"][audit.TARGET]["by_robot"])
    assert roster
    plan = {**plan, "robots": {"100": roster}, "lineage_sha256": {}}
    prepared = (plan, {}, data, times, {100: inputs}, {100: record})
    monkeypatch.setattr(audit, "_prepare", lambda *_: prepared)
    return plan, part, data, inputs, record


@pytest.mark.parametrize("change", [None, "model", "roster", "index", "pairs", "support", "score"])
def test_rank_same_robots_only(experiment, change, monkeypatch):
    plan, part, data, inputs, record = experiment
    held, weights, rows, pair = inputs
    robot = plan["robots"]["100"][0]
    if change == "model":
        rows["control"]["model_sha256"] = "stale"
    elif change == "roster":
        plan["robots"]["100"].append("extra")
    elif change == "index":
        held[:] = held[::-1]
    elif change == "pairs":
        pair["by_robot"][robot][0][-1] += 1
    elif change == "support":
        pair["runs"]["by_robot"][robot]["by_class"][audit.TARGET]["windows"] += 1
    elif change == "score":
        monkeypatch.setattr(audit.lgb.Booster, "predict", lambda *_args, **_kw: np.array([[np.nan]]))
    if change:
        with pytest.raises(ValueError):
            audit.rank_partition(plan, part, data, inputs)
        return
    results, blocks = audit.rank_partition(plan, part, data, inputs)
    assert sorted(results) == plan["robots"]["100"]
    assert {row[0] for row in blocks} == set(results)
    assert all(len(row) == len(audit.COLUMNS) for row in blocks)
    for r, result in results.items():
        old = pair["runs"]["by_robot"][r]["by_class"]
        e = old[audit.TARGET]
        rest = result["comparisons"]["rest"]
        assert rest["positive_runs"] == e["runs"]
        assert rest["negative_runs"] == sum(v["runs"] for k, v in old.items() if k != audit.TARGET)
        for m in audit.MODES:
            assert result["correct_type_windows"][m] == e[m]["correct_type_windows"]
            assert sum(k * n for key, mode, k, n, *_ in blocks if key == r and mode == m) == e["windows"]
            assert rest[m]["positive_windows"] == e["windows"]


@pytest.mark.parametrize("change", [None, "histogram", "plan", "input", "second_split"])
def test_audit_checks_every_holdout_before_ranking(tmp_path, experiment, monkeypatch, change):
    plan, part, data, inputs, record = experiment
    out = tmp_path / "output"
    args = [tmp_path / source for source in ("data", "models", "runs")] + [out]
    if change == "histogram":
        record["by_actual"].clear()
    elif change == "plan":
        plan["lineage_sha256"]["missing"] = "invalid"
    elif change == "input":
        original = audit.previous.replay

        def replay(*args):
            result = original(*args)
            (out / "run_plan.json").write_bytes(b"changed")
            return result

        monkeypatch.setattr(audit.previous, "replay", replay)
    elif change == "second_split":
        plan["partitions"].append({**part, "split_seed": 2026})
        prior = audit._prepare(*args[:3])
        prior[4][2026] = inputs
        prior[5][2026] = {**record, "split_seed": 2026, "holdout_runs": -1}
    if change:
        monkeypatch.setattr(audit, "rank_partition", lambda *_: pytest.fail("premature score audit"))
        with pytest.raises(ValueError):
            audit.audit(*args)
        assert not (out / "e_ranking_report.json").exists() and not list(out.glob("*.csv"))
        assert json.loads((out / "training_events.jsonl").read_text().splitlines()[-1])["event"] == "audit_failed"
        return
    report = audit.audit(*args)
    item = report["completed_partitions"][0]
    stats = audit._read(out / item["report_file"], item["report_sha256"])
    assert stats["blocks_sha256"] == audit.file_sha256(out / stats["blocks_file"])
    with (out / stats["blocks_file"]).open(newline="") as stream:
        header, *rows = csv.reader(stream)
    assert header == audit.COLUMNS and len(rows) == item["block_rows"]
    assert all(cell.isdecimal() for row in rows for cell in row[2:])
    with pytest.raises(ValueError, match="new directory"):
        audit.audit(*args)


@pytest.mark.parametrize("source", ["runs", "models", "data"])
def test_reject_output_inside_inputs_before_reading(tmp_path, source):
    with pytest.raises(ValueError, match="separate"):
        audit.audit(tmp_path / "data", tmp_path / "models", tmp_path / "runs", tmp_path / source / "audit")
