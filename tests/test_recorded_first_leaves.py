"""Reconcile public first-round counts without sensor rows or model weights."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

EXP = Path(__file__).resolve().parents[1] / "docs/experiments"
ROOT = EXP / "diagnosis-first-leaves-20261230"
PRIOR = EXP / "diagnosis-rare-rounds-20261229"
BASE = EXP / "diagnosis-min-child-20261228"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_replay_lineage_and_scope():
    plan, report = (read(ROOT / name) for name in ("run_plan.json", "first_leaves_report.json"))
    old = read(PRIOR / "run_plan.json")
    events = [json.loads(line) for line in (ROOT / "training_events.jsonl").read_bytes().splitlines()]
    assert [e["event"] for e in events] == ["audit_started", "partition_completed", "partition_completed",
                                             "audit_completed"]
    assert events[0]["plan_sha256"] == report["plan_sha256"] == sha(ROOT / "run_plan.json")
    assert events[-1]["report_sha256"] == sha(ROOT / "first_leaves_report.json")
    assert report["input_hashes_unchanged"] and plan["rule"]["iteration"] == 1
    assert plan["rule"]["trees"] == ["E-RBT-N", "정상"]
    assert plan["modes"] == ["control", "child160"]
    assert all(plan[k] == old[k] for k in ("partitions", "class_order", "environment", "feature_policy", "modes"))
    for obj in (plan, report):
        assert obj["diagnostic_only"] and obj["new_fits"] == 0
        assert not any(obj[k] for k in ("automatic_selection", "automatic_promotion", "round_selection",
                                        "threshold_changed", "official_validation_evaluated",
                                        "operating_model_evaluated"))
    hashes = plan["lineage_sha256"]
    assert all(hashes[k] == v for k, v in old["lineage_sha256"].items())
    for f in ("run_plan.json", "rare_rounds_report.json", "split-100.json", "split-2026.json"):
        assert hashes["prior/" + f] == hashes["audit/" + f] == sha(PRIOR / f)
    for seed, item, event in zip([100, 2026], report["completed_partitions"], events[1:3], strict=True):
        assert item["split_seed"] == seed and all(event[k] == v for k, v in item.items())
        assert all(item[k] for k in ("first_histograms_verified", "fit_leaf_counts_verified",
                                     "raw_and_predictions_verified"))
        path = ROOT / f"split-{seed}.json"
        assert item["report_sha256"] == sha(path) and item["report_file"] == path.name
        assert read(path)["plan_sha256"] == report["plan_sha256"]


def expected_calls(old, mode, target):
    calls = Counter()
    for robot, history in old["by_mode"][mode].items():
        first, _, hist = history[0]
        assert first == 1
        for row in hist:
            if row[0] == target:
                calls[robot, row[1]] += row[-1]
    return calls


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("mode", ["control", "child160"])
def test_routes_and_sample_weights(index, mode):
    plan = read(ROOT / "run_plan.json")
    part, names = plan["partitions"][index], plan["class_order"]
    seed, n = part["split_seed"], names.index("E-RBT-N")
    prior = read(PRIOR / f"split-{seed}.json")
    split = read(ROOT / f"split-{seed}.json")
    row = split["by_mode"][mode]
    assert split["split_seed"] == seed
    assert len(row["leaf_counts"]) == len(names) == 9 and set(row["trees"]) == {"E-RBT-N", "정상"}
    baseline = read(BASE / "paired_counts.json")["partitions"][index]["fit"]
    frequency = np.array(split["fit_support"])
    np.testing.assert_array_equal(frequency, [baseline["by_class"][k]["windows"] for k in names])
    assert frequency.sum() == part["fit_rows"]
    # Independent class-level reconstruction of capped, mean-normalized fit weights.
    weights = np.minimum(np.sqrt(part["fit_rows"] / (len(names) * frequency)), 10.)
    weights /= np.average(weights, weights=frequency)
    for scope in ("fit", "holdout"):
        calls = Counter()
        for robot, target, normal, pred, count in row["routes"][scope]:
            assert robot in part[scope + "_assets"] and count > 0
            assert 0 <= target < row["leaf_counts"][n] and 0 <= normal < row["leaf_counts"][names.index("정상")]
            calls[robot, pred] += count
        assert calls == expected_calls(prior[scope], mode, n)
        assert sum(calls.values()) == prior[scope]["actual_target"]
    for axis, tree in enumerate(plan["rule"]["trees"], start=1):
        visited = {}
        for scope in ("fit", "holdout"):
            visited[scope] = Counter()
            for route in row["routes"][scope]:
                visited[scope][route[axis]] += route[-1]
        leaves = row["trees"][tree]
        assert sorted(visited["fit"].keys() | visited["holdout"].keys()) == [v["leaf_index"] for v in leaves]
        for leaf in leaves:
            idx = leaf["leaf_index"]
            counts = np.asarray(leaf["fit_class_counts"])
            assert counts.dtype.kind in "iu" and (counts >= 0).all() and counts.sum() == leaf["fit_rows"]
            assert counts[n] == visited["fit"][idx] and leaf["holdout_target_rows"] == visited["holdout"][idx]
            robots = {r[0] for r in row["routes"]["fit"] if r[axis] == idx}
            assert len(robots) == leaf["fit_target_robots"] <= leaf["fit_robots"]
            assert 1 <= leaf["fit_robots"] <= min(len(part["fit_assets"]), counts.sum())
            np.testing.assert_allclose(counts * weights, leaf["fit_class_weight_sums"], rtol=1e-10, atol=0)
            assert leaf["fit_weight_sum"] == pytest.approx(counts @ weights, rel=1e-10)
        assert (np.sum([v["fit_class_counts"] for v in leaves], axis=0) <= frequency).all()
    focus = [v for v in row["trees"]["E-RBT-N"] if v["holdout_target_rows"]]
    if mode == "control":
        assert len(focus) == 1 and focus[0]["fit_class_counts"][names.index("정상")] == 0
        assert focus[0]["fit_target_robots"] == 9
    else:
        assert sum(v["holdout_target_rows"] for v in focus if not v["fit_class_counts"][n]) == [3, 2][index]
        assert all(v["fit_class_counts"][names.index("정상")] > v["fit_rows"] / 2 for v in focus)
