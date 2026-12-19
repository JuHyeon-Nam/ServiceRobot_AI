"""Independent checks from the public sparse pairs, without loading the audit implementation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

EXPERIMENTS = Path(__file__).resolve().parents[1] / "docs/experiments"
SOURCE = EXPERIMENTS / "diagnosis-run-weights-20261218"
CURRENT = EXPERIMENTS / "diagnosis-robot-sensitivity-20261219"
BASE, ADJUSTED = "sqrt_balanced", "within_cell_run_sqrt"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_published_scope_hashes_and_events():
    report = read(CURRENT / "sensitivity_report.json")
    plan = read(CURRENT / "run_plan.json")
    start, *steps, end = [json.loads(line) for line in (CURRENT / "training_events.jsonl").read_bytes().splitlines()]
    assert start["event"] == "audit_started" and end["event"] == "audit_completed"
    assert sha(CURRENT / "sensitivity_report.json") == end["report_sha256"]
    assert report["plan_sha256"] == start["plan_sha256"] == sha(CURRENT / "run_plan.json")
    assert plan["control"] == BASE and plan["candidate"] == ADJUSTED
    assert plan["class_order"] == read(SOURCE / "paired_counts.json")["class_order"]
    assert plan["macro_f1"] == "fixed_nine_labels_zero_division_0"
    assert not plan["pooled"] and not plan["refit"]
    for obj in (plan, report):
        assert obj["diagnostic_only"] and not any(obj[k] for k in (
            "automatic_selection", "automatic_promotion", "operating_model_evaluated", "official_validation_evaluated"))
    for key in ("run_plan.json", "weight_report.json", "paired_counts.json"):
        assert plan["source_sha256"][key] == sha(SOURCE / key)
    assert len(steps) == len(report["completed_partitions"]) == len(plan["exclusions"]) == 2
    stdout = (CURRENT / "audit.log").read_text().splitlines()
    for i, (seed, rows) in enumerate(((100, 189019), (2026, 178822))):
        item = report["completed_partitions"][i]
        assert item["split_seed"] == seed and item["exclusions"] == 5 and item["holdout_rows"] == rows
        assert item["report_file"] == f"split-{seed}.json"
        assert sha(CURRENT / item["report_file"]) == item["report_sha256"]
        assert steps[i]["event"] == "partition_completed" and all(steps[i][k] == v for k, v in item.items())
        assert stdout[i] == f"split={seed} rows={rows} exclusions=5"


def metrics(actual, pred, weights, normal):
    labels = np.arange(9)
    cm = confusion_matrix(actual, pred, labels=labels, sample_weight=weights)
    f1 = f1_score(actual, pred, sample_weight=weights, labels=labels, zero_division=0, average=None)
    healthy = actual == normal
    misses = weights[(~healthy) & (pred == normal)].sum()
    alarms = weights[healthy & (pred != normal)].sum()
    scores = {"macro_f1": f1.mean(), "accuracy": accuracy_score(actual, pred, sample_weight=weights),
              "normal_false_alarm_rate": alarms / weights[healthy].sum(),
              "fault_miss_rate": misses / weights[~healthy].sum(),
              "normal_false_alarm_rows": alarms, "fault_miss_rows": misses,
              "wrong_fault_type_rows": weights[(~healthy) & (pred != normal) & (actual != pred)].sum(),
              "correct_fault_type_rows": weights[(~healthy) & (actual == pred)].sum()}
    return scores, cm, f1


@pytest.mark.parametrize("index", [0, 1])
def test_all_retained_robot_subsets_against_weighted_sklearn_and_paired_flows(index):
    source = read(SOURCE / "paired_counts.json")
    seed = source["partitions"][index]["split_seed"]
    names, pairs = source["class_order"], source["partitions"][index]["by_robot"]
    result = read(CURRENT / f"split-{seed}.json")
    plan = read(CURRENT / "run_plan.json")
    assert plan["exclusions"][index] == {"split_seed": seed, "one_at_a_time": sorted(pairs)}
    assert result["plan_sha256"] == sha(CURRENT / "run_plan.json") and result["split_seed"] == seed
    previous = read(SOURCE / f"split-{seed}/weight_partition.json")["experiments"]
    assert set(result["exclude_one"]) == set(pairs)
    normal = names.index("정상")
    for omit, row in [(None, result["full"]), *result["exclude_one"].items()]:
        keep = sorted(set(pairs) - {omit})
        assert row["robots"] == keep
        # Each sparse tuple becomes one weighted sklearn observation; no 3D array or subtraction.
        y, b, c, count = np.array([entry for k in keep for entry in pairs[k]]).T
        assert row["rows"] == count.sum() and row["normal_rows"] == count[y == normal].sum()
        assert row["fault_rows"] == count[y != normal].sum()
        control, cm, f1 = metrics(y, b, count, normal)
        candidate, new_cm, new_f1 = metrics(y, c, count, normal)
        assert row[BASE] == pytest.approx(control, abs=1e-14)
        assert row[ADJUSTED] == pytest.approx(candidate, abs=1e-14)
        assert row["delta"] == pytest.approx({k: candidate[k] - v for k, v in control.items()}, abs=1e-14)
        if omit is None:
            for mode, matrix in ((BASE, cm), (ADJUSTED, new_cm)):
                np.testing.assert_array_equal(matrix, previous[mode]["holdout_metrics"]["confusion_matrix"])
        else:
            for k, v in control.items():
                assert row["sign_reversed"][k] == ((candidate[k] - v) * result["full"]["delta"][k] < 0)
        for i, name in enumerate(names):
            robots = sum(any(entry[0] == i for entry in pairs[k]) for k in keep)
            assert row["per_class"][name] == pytest.approx({
                "support": cm[i].sum(), "robots": robots, "control_f1": f1[i],
                "candidate_f1": new_f1[i], "delta_f1": new_f1[i] - f1[i]}, abs=1e-14)
        assert row["absent_classes"] == [k for i, k in enumerate(names) if not cm[i].sum()]
        t = row["transitions"]
        assert t["changed"] == count[b != c].sum()
        assert t["miss_resolved"] == count[(y != normal) & (b == normal) & (c != normal)].sum()
        assert t["miss_resolved_to_correct_type"] == count[(y != normal) & (b == normal) & (c == y)].sum()
        assert t["false_alarm_resolved"] == count[(y == normal) & (b != normal) & (c == normal)].sum()
        assert t["fault_type_gained"] == count[(y != normal) & (b != y) & (c == y)].sum()
        assert t["miss_new"] - t["miss_resolved"] == row["delta"]["fault_miss_rows"]
        assert t["false_alarm_new"] - t["false_alarm_resolved"] == row["delta"]["normal_false_alarm_rows"]
        assert t["fault_type_gained"] - t["fault_type_lost"] == row["delta"]["correct_fault_type_rows"]
        if omit is not None:
            for k, value in t.items():
                assert value + result["transitions_by_robot"][omit][k] == result["full"]["transitions"][k]


def test_concentration_and_missing_support_distinguish_the_reversal():
    for seed, robot, peak, total in [(100, "배송로봇03", 703, 775), (2026, "배송로봇02", 410, 477)]:
        result = read(CURRENT / f"split-{seed}.json")
        rows = result["exclude_one"]
        assert result["most_changes"] == {"robots": [robot], "rows_each": peak, "share_each": peak / total}
        assert result["transitions_by_robot"][robot]["changed"] == peak
        assert result["full"]["transitions"]["changed"] == total
        assert rows[robot]["absent_classes"] == ["E-INF-A"]
        assert rows[robot]["per_class"]["E-INF-E"]["robots"] == 1
        assert rows[robot]["per_class"]["E-INF-E"]["candidate_f1"] == 0
        assert [k for k, row in rows.items() if row["sign_reversed"]["macro_f1"]] == (
            [] if seed == 100 else [robot])
        assert all(row["delta"]["macro_f1"] > 0 for row in rows.values() if not row["absent_classes"])


def test_e_inf_e_precision_gain_does_not_imply_more_correct_fault_types():
    full = read(CURRENT / "split-2026.json")["full"]
    source = read(SOURCE / "split-2026/weight_partition.json")["experiments"]
    for mode, hits, normal, other in ((BASE, 143, 1549, 502), (ADJUSTED, 134, 1228, 442)):
        metrics = source[mode]["holdout_metrics"]
        names = metrics["class_order"]
        predicted = np.asarray(metrics["confusion_matrix"])[:, names.index("E-INF-E")]
        assert predicted[names.index("E-INF-E")] == hits
        assert predicted[names.index("정상")] == normal
        assert predicted[names.index("E-INF-A")] == other
        assert predicted.sum() == hits + normal + other
    share = full["per_class"]["E-INF-E"]["delta_f1"] / 9 / full["delta"]["macro_f1"]
    assert round(100 * share, 2) == 95.77
