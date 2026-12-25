"""Synthetic replay, control lineage and run-boundary checks for the leaf experiment."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_leaf_pairs as audit
from test_benchmark_leaf_budget import synthetic_pair
from test_holdout_runs import NAMES, example


@pytest.mark.parametrize("scope", [None, "overall", "by_length", "by_class", "by_robot"])
def test_windows_and_control_runs(scope):
    y, robots, t, old = example()
    base = audit.prior.summarize(y, robots, t, old, NAMES)
    predictions = dict(zip(audit.MODES, old.values()))
    rows = {mode: {"holdout_metrics": audit.metrics_with_assets(y, np.eye(3)[values], robots, NAMES)}
            for mode, values in predictions.items()}
    if scope:
        base[scope].clear()
        with pytest.raises(ValueError, match="control run"):
            audit.compare(y, robots, t, predictions, NAMES, rows, base)
        return
    pair = audit.compare(y, robots, t, predictions, NAMES, rows, base)
    assert "equal_runs" not in json.dumps(pair)
    assert pair["runs"]["overall"]["fault"]["transitions"] == [[1, 1, 0], [0, 0, 1], [1, 0, 1]]
    assert pair["runs"]["overall"]["normal"]["transitions"] == [[0, 1], [1, 0]]
    faults = pair["fault_outcomes"]["all_faults"]
    assert faults["control"]["miss_rate"] == 4 / 8
    assert faults["leaves31"]["correct_rate"] == 2 / 8
    assert pair["robot_fault_totals"]["b"]["leaves31"]["wrong_type_rate"] == 0


@pytest.mark.parametrize("sizes", [[31, 10], [32, 1], [0, 1], [31], []])
def test_actual_leaf_counts(sizes):
    model = SimpleNamespace(dump_model=lambda: {"tree_info": [{"num_leaves": k} for k in sizes]})
    if sizes == [31, 10]:
        assert audit.tree_sizes(model, "leaves31", 2) == {
            "trees": 2, "at_limit": 1, "leaf_histogram": {"10": 1, "31": 1}}
    else:
        with pytest.raises(ValueError, match="tree count"):
            audit.tree_sizes(model, "leaves31", 2)


@pytest.mark.parametrize("change", [None, "model", "manifest", "partition", "seed", "times", "score", "labels"])
def test_restore_and_replay(tmp_path, monkeypatch, change):
    plan, paths, data, indices = audit_input = synthetic_pair(tmp_path)
    monkeypatch.setattr(audit.train, "_prepare", lambda _: audit_input)
    original = data.copy()
    folder = tmp_path / "experiment"
    report = audit.train.benchmark(tmp_path / "input", folder)
    item, part = report["completed_partitions"][0], plan["partitions"][0]
    held = indices[100][1]
    y, robots = original["y"][held], original["groups"][held]
    names = plan["class_order"]
    features = audit.make_feature_matrix_batched(original["X"][held], original["S"][held])
    model = audit.lgb.Booster(model_file=str(tmp_path / "reference/full.lgb.txt"))
    pred = model.predict(features, num_threads=2).argmax(axis=1)
    times = np.array([f"2026-01-01T00:{i // 60:02}:{i % 60:02}Z" for i in range(len(data["y"]))])
    prior = audit.prior.summarize(y, robots, times[held], {k: pred for k in audit.prior.MODES}, names)
    prior["split_seed"] = 100
    if change in ("model", "manifest", "partition"):
        root = folder / "split-100"
        path = root / {"model": "leaves31/full.lgb.txt", "manifest": "control/full.json",
                       "partition": "leaf_partition.json"}[change]
        path.write_bytes(path.read_bytes() + b" ")
    elif change == "seed":
        item["split_seed"] = 2026
    elif change == "times":
        times[held[0]] = times[held[1]]
    elif change == "score":
        item["macro_f1"]["leaves31"] = -1
    elif change == "labels":
        original["y"][held[0]] += 1
    if change:
        with pytest.raises(ValueError):
            audit.replay(folder, plan, part, item, original, times, prior)
        return
    pair = audit.replay(folder, plan, part, item, original, times, prior)
    assert pair["both_metrics_reproduced"] and pair["control_runs_reproduced"]
    assert pair["tree_sizes"]["control"]["trees"] == 18
    assert pair["sensitivity"]["full"]["rows"] == len(held)
    assert all("leaves31" in v for v in pair["sensitivity"]["exclude_one"].values())


def test_refuse_overwrite_and_partial_comparison(tmp_path):
    audit.write_json(tmp_path / "run_plan.json", {})
    audit.write_json(tmp_path / "leaf_report.json", {"schema": audit.train.REPORT,
                     "plan_sha256": audit.file_sha256(tmp_path / "run_plan.json"), "completed_fits": 2})
    with pytest.raises(ValueError, match="complete"):
        audit.audit(tmp_path / "unused", tmp_path)
    target = tmp_path / "paired_counts.json"
    target.write_bytes(b"keep")
    with pytest.raises(ValueError, match="fresh"):
        audit.audit(tmp_path / "unused", tmp_path)
    assert target.read_bytes() == b"keep"
