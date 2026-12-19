"""Synthetic changes and malformed inputs; no training, private data or model files."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import audit_robot_sensitivity as run
from diagnosis_robot_sensitivity import ADJUSTED, BASE, paired_cube, sensitivity

NAMES = ["A", "정상", "B"]


def cube(*rows):
    return paired_cube(list(rows), len(NAMES), sum(r[-1] for r in rows))


@pytest.mark.parametrize("bad", [-1, 0, 1.0, 1.5, True, None, "1", 2, 2**64])
def test_count_bounds_before_array_conversion(bad):
    with pytest.raises(ValueError):
        paired_cube([[1, 1, 1, bad]], 3, 1)


@pytest.mark.parametrize("bad", [-1, 3, False, 1.0, "0", None, 10**100])
def test_reject_indices(bad):
    for i in range(3):
        row = [1, 1, 1, 1]
        row[i] = bad
        with pytest.raises(ValueError):
            paired_cube([row], 3, 1)


@pytest.mark.parametrize("records,total", [
    ([[0, 0, 0, 1], [0, 0, 0, 1]], 2), ([[0, 0, 0, 1]], 2),
    ([[0, 0, 0, 1], [1, 1, 1, 2]], 2), ([], 0), ([[0, 0, 0]], 1),
    ([[0, 0, 0, 2**63]], 2**63), (None, 1),
])
def test_duplicate_coordinates_wrong_totals_and_bad_shapes(records, total):
    with pytest.raises(ValueError):
        paired_cube(records, 3, total)


def test_keep_fixed_labels_missing_support_and_undefined_rates():
    robots = {"fault": cube([0, 0, 0, 3]), "normal": cube([1, 1, 1, 4])}
    result = sensitivity(robots, NAMES)
    assert result["most_changes"] == {"robots": [], "rows_each": 0, "share_each": None}
    assert result["full"][BASE]["macro_f1"] == pytest.approx(2 / 3)
    row = result["exclude_one"]["fault"]
    assert row["absent_classes"] == ["A", "B"] and row["per_class"]["A"]["robots"] == 0
    assert row[ADJUSTED]["macro_f1"] == pytest.approx(1 / 3)
    assert row[BASE]["fault_miss_rate"] is None and row["delta"]["fault_miss_rate"] is None
    assert row["sign_reversed"]["fault_miss_rate"] is None
    assert row["sign_reversed"]["macro_f1"] is False
    other = result["exclude_one"]["normal"]
    assert other[BASE]["normal_false_alarm_rate"] is None and other["delta"]["fault_miss_rate"] == 0
    with pytest.raises(ValueError):
        sensitivity({"one": robots["normal"]}, NAMES)


def test_type_errors_are_not_misses_and_paired_flows_are_directional():
    robots = {"a": cube([0, 1, 2, 7], [2, 1, 2, 4], [0, 0, 1, 3], [2, 0, 1, 1]),
              "b": cube([1, 0, 1, 5], [1, 1, 2, 8], [2, 0, 2, 2], [0, 0, 2, 6])}
    result = sensitivity(robots, NAMES)
    full = result["full"]
    assert full["transitions"] == dict(changed=36, miss_resolved=11, miss_new=4, false_alarm_resolved=5,
                                       false_alarm_new=8, miss_resolved_to_correct_type=4,
                                       fault_type_gained=6, fault_type_lost=9)
    assert full["delta"]["normal_false_alarm_rows"] == 3 and full["delta"]["fault_miss_rows"] == -7
    assert full["delta"]["wrong_fault_type_rows"] == 10 and full["delta"]["correct_fault_type_rows"] == -3
    assert full["per_class"]["A"]["robots"] == 2
    assert result["most_changes"]["robots"] == ["b"]
    assert result["exclude_one"]["a"]["transitions"] == result["transitions_by_robot"]["b"]


def test_sub_rounding_sign_reversal_and_ties():
    robots = {"a": cube([0, 1, 0, 2], [0, 0, 0, 10**8]),
              "b": cube([0, 0, 1, 1], [0, 0, 0, 10**8]), "c": cube([1, 1, 1, 10**8])}
    result = sensitivity(robots, NAMES)
    full, removed = result["full"], result["exclude_one"]["a"]
    assert round(full[BASE]["macro_f1"], 6) == round(full[ADJUSTED]["macro_f1"], 6)
    for key in ("macro_f1", "accuracy"):
        assert full["delta"][key] > 0 > removed["delta"][key]
        assert removed["sign_reversed"][key] and not result["exclude_one"]["b"]["sign_reversed"][key]
    robots["b"] = cube([0, 0, 1, 2])
    tied = sensitivity(robots, NAMES)
    assert tied["most_changes"] == {"robots": ["a", "b"], "rows_each": 2, "share_each": 0.5}
    assert not tied["exclude_one"]["a"]["sign_reversed"]["macro_f1"]


def test_duplicate_json_keys_and_unbound_bytes(tmp_path):
    path = tmp_path / "data.json"
    raw = b'{"robots":{"abc":1,"abc":2}}'
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="duplicate"):
        run._read(path, hashlib.sha256(raw).hexdigest())
    with pytest.raises(ValueError, match="digest"):
        run._read(path, "unverified")


def read(name):
    return json.loads((run.SOURCE / name).read_bytes())


@pytest.mark.parametrize("mutation", ["split", "membership", "index", "manifest", "classes", "control", "candidate"])
def test_reject_mixed_or_inconsistent_evidence(mutation):
    plan, pairs = read("run_plan.json"), read("paired_counts.json")
    part, paired = plan["partitions"][0], pairs["partitions"][0]
    child = read("split-100/weight_partition.json")
    manifests = {k: read(f"split-100/{k}/full.json") for k in (BASE, ADJUSTED)}
    if mutation == "split":
        child = read("split-2026/weight_partition.json")
    elif mutation == "membership":
        paired["by_robot"]["unexpected"] = paired["by_robot"].pop(part["holdout_assets"][0])
    elif mutation == "index":
        paired["holdout_index_sha256"] = pairs["partitions"][1]["holdout_index_sha256"]
    elif mutation == "manifest":
        manifests[ADJUSTED]["model_sha256"] = "wrong"
    elif mutation == "classes":
        plan["class_order"].reverse()
    else:
        # Preserve the total and the other prediction marginal.
        robot = part["holdout_assets"][0]
        row = paired["by_robot"][robot][0]
        axis = 1 if mutation == "control" else 2
        row[axis] = (row[axis] + 1) % 9
    with pytest.raises(ValueError):
        run.verify_partition(plan, part, paired, child, manifests)


def test_failure_preserves_plan_and_refuses_output_reuse(tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setattr(run, "load_inputs", lambda _: (NAMES, {100: {"r": cube([0, 1, 0, 1])}}, "synthetic"))
    with pytest.raises(ValueError, match="two robots"):
        run.audit(out)
    assert "audit_failed" in (out / "training_events.jsonl").read_text()
    assert not (out / "sensitivity_report.json").exists()
    original = (out / "run_plan.json").read_bytes()
    with pytest.raises(ValueError, match="new directory"):
        run.audit(out)
    assert (out / "run_plan.json").read_bytes() == original
    link = tmp_path / "alias"
    link.symlink_to(out, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        run.audit(link / "new")
