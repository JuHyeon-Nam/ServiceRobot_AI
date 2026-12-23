"""Reconcile published run masses, model evidence and paired predictions without raw data."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

EXP = Path(__file__).resolve().parents[1] / "docs/experiments"
CURRENT = EXP / "diagnosis-equal-runs-20261223"
PREVIOUS = EXP / "diagnosis-extra-trees-20261221"
RUNS = EXP / "diagnosis-run-ranks-20261222"
LENGTHS = EXP / "diagnosis-fit-runs-20261217"
MODES = ("control", "equal_runs")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def events(folder):
    return [json.loads(s) for s in (folder / "training_events.jsonl").read_bytes().splitlines()]


def test_frozen_scope_and_input_evidence():
    plan = read(CURRENT / "run_plan.json")
    reference = read(PREVIOUS / "run_plan.json")
    report = read(CURRENT / "weight_report.json")
    pairs = read(CURRENT / "paired_counts.json")
    for obj in (plan, report, pairs):
        assert obj["diagnostic_only"] and not any(obj[k] for k in (
            "automatic_selection", "automatic_promotion", "official_validation_evaluated", "operating_model_evaluated"))
    assert plan["planned_fits"] == report["completed_fits"] == 4 and report["input_hashes_unchanged"]
    assert report["plan_sha256"] == sha(CURRENT / "run_plan.json")
    assert pairs["report_sha256"] == sha(CURRENT / "weight_report.json")
    assert pairs["columns"] == ["actual", *MODES, "windows"] and pairs["class_order"] == plan["class_order"]
    assert plan["parameters"] == reference["parameters"]["control"] and plan["training_seed"] == 42
    assert plan["rounds"] == 80 and plan["normal_ratio"] is None and plan["weight_source"] == "fit_only"
    assert plan["weight_mode"] == "sqrt_balanced" and plan["candidate_policy"]["include_normal"]
    assert plan["candidate_policy"]["max_gap_ns"] == 60_000_000_000
    assert not plan["candidate_policy"]["multiplier_clipped"]
    assert not any(plan[k] for k in ("fit_eval_set", "early_stopping", "parameter_search"))
    assert plan["feature_policy"] == reference["feature_policy"] and plan["context_encoding"] == "numeric"
    assert plan["data_kind"] == "aihub_recorded" and plan["reused_training_holdouts"]
    for folder, report_file in ((PREVIOUS, "tree_report.json"), (RUNS, "run_ranks_report.json")):
        hashes = plan["lineage_sha256"]
        assert hashes[report_file] == sha(folder / report_file)
        assert hashes[report_file + "_plan"] == sha(folder / "run_plan.json")
        assert read(folder / "run_plan.json")["lineage_sha256"].items() <= hashes.items()
    for parts in (plan["partitions"], report["completed_partitions"], pairs["partitions"]):
        assert [p["split_seed"] for p in parts] == [100, 2026]
    start, *steps, end = events(CURRENT)
    assert start["plan_sha256"] == report["plan_sha256"]
    assert end["report_sha256"] == sha(CURRENT / "weight_report.json")
    assert [s["event"] for s in steps] == ["partition_completed"] * 2
    assert all(all(step[k] == v for k, v in item.items())
               for step, item in zip(steps, report["completed_partitions"], strict=True))


@pytest.mark.parametrize("index", [0, 1])
def test_cell_weights_from_previous_length_histograms(index):
    plan = read(CURRENT / "run_plan.json")
    part = plan["partitions"][index]
    seed, hist = part["split_seed"], part["weight_audit"]
    prev = read(PREVIOUS / "run_plan.json")["partitions"][index]
    assert all(part[k] == v for k, v in prev.items())
    assert not set(part["fit_assets"]) & set(part["holdout_assets"]) and not part["holdout_support"]["sufficient_support"]
    assert part["fit_rows"] + part["holdout_rows"] == 807665
    assert part["weight_sha256"]["control"] == prev["sample_weight_sha256"] != part["weight_sha256"]["equal_runs"]
    frozen = read(RUNS / "run_plan.json")["partitions"][index]
    for k in ("fit_runs", "fit_cells", "lengths_sha256", "ordered_index_sha256"):
        assert hist[k] == frozen[k]
    path = LENGTHS / f"split-{seed}.json"
    assert sha(path) == plan["lineage_sha256"][f"audit_split_{seed}"]
    by_robot = read(path)["by_robot"]
    assert set(hist["by_class"]) == set(plan["class_order"])
    count = 0
    for name, table in hist["by_class"].items():
        expected = {r: v["by_class"][name] for r, v in by_robot.items() if name in v["by_class"]}
        assert set(table["per_robot"]) == set(expected)
        for robot, cell in table["per_robot"].items():
            count += 1
            prev_cell = expected[robot]
            assert cell["length_counts"] == prev_cell["length_counts"]
            lengths = list(map(int, cell["length_counts"]))
            n, r, s = prev_cell["rows"], prev_cell["runs"], prev_cell["singletons"]
            assert (cell["rows"], cell["runs"], cell["singleton_runs"]) == (n, r, s)
            assert cell["min_multiplier"] == pytest.approx(n / (r * max(lengths)))
            assert cell["max_multiplier"] == pytest.approx(n / (r * min(lengths)))
            assert cell["control"]["total"] == pytest.approx(cell["equal_runs"]["total"])
            for mode, max_share, single in (("control", 1/n, s/n), ("equal_runs", 1/(r*min(lengths)), s/r)):
                assert cell[mode]["max_window_share"] == pytest.approx(max_share)
                assert cell[mode]["singleton_share"] == pytest.approx(single)
    assert count == hist["fit_cells"]
    for item, children in [(hist["overall"], hist["by_class"]), *(
            (v, v["per_robot"]) for v in hist["by_class"].values())]:
        for key in ("rows", "runs", "singleton_runs"):
            assert item[key] == sum(c[key] for c in children.values())
        for mode in MODES:
            group = [c[mode] for c in children.values()]
            mass = sum(c["total"] for c in group)
            assert item[mode]["total"] == pytest.approx(mass)
            assert item[mode]["singleton_share"] == pytest.approx(sum(c["singleton_share"] * c["total"] for c in group) / mass)
            assert item[mode]["max_window_share"] == pytest.approx(max(c["max_window_share"] * c["total"] for c in group) / mass)
    assert hist["overall"]["equal_runs"]["total"] == pytest.approx(part["fit_rows"])


@pytest.mark.parametrize("index", [0, 1])
def test_control_and_model_records(index):
    plan = read(CURRENT / "run_plan.json")
    part = plan["partitions"][index]
    item = read(CURRENT / "weight_report.json")["completed_partitions"][index]
    path = CURRENT / item["report_file"]
    assert item["report_sha256"] == sha(path)
    rows = read(path)["experiments"]
    seed = part["split_seed"]
    old = PREVIOUS / f"split-{seed}/tree_partition.json"
    assert plan["lineage_sha256"][f"tree_report.json_{seed}"] == sha(old)
    control = read(old)["experiments"]["control"]
    for key in ("model_sha256", "holdout_metrics", "per_robot_class_metrics", "native_parameters"):
        assert rows["control"][key] == control[key]
    assert item["control_model_reproduced"] and item["control_metrics_reproduced"] and item["same_native_settings"]
    assert rows["control"]["native_parameters"] == rows["equal_runs"]["native_parameters"]
    params = rows["control"]["native_parameters"]
    assert params["seed"] == 42 and params["num_threads"] == 2 and params["extra_trees"] is False
    for mode, row in rows.items():
        folder = path.parent / mode
        assert row["manifest_sha256"] == sha(folder / "full.json")
        assert all(row[k] == v for k, v in read(folder / "full.json").items())
        assert row["parameters"] == plan["parameters"] and row["feature_policy"] == plan["feature_policy"]
        assert row["sample_weight_sha256"] == part["weight_sha256"][mode]
        assert row["reloaded_scores_match"] and row["actual_iterations"] == 80
        start, done = events(folder)
        assert start["event"] == "fit_started" and done["event"] == "fit_completed"
        assert done["model_sha256"] == row["model_sha256"]
        assert done["macro_f1"] == item["macro_f1"][mode] == row["holdout_metrics"]["macro_f1"]


def check_metrics(rows, entries, names, robot=None):
    y, before, after, weights = np.array(entries).T
    assert weights.dtype.kind in "iu" and np.all(weights > 0)
    assert len(set(zip(y, before, after))) == len(entries)
    assert all(np.all((v >= 0) & (v < len(names))) for v in (y, before, after))
    labels = np.arange(len(names))
    for mode, pred in zip(MODES, (before, after)):
        row = rows[mode]
        m = row["holdout_metrics"]
        matrix = confusion_matrix(y, pred, labels=labels, sample_weight=weights)
        if robot is None:
            summary, classes = m, m["per_class"]
        else:
            summary = m["asset_error_analysis"]["per_asset"][robot]
            classes = row["per_robot_class_metrics"][robot]
        np.testing.assert_array_equal(matrix, summary["confusion_matrix"])
        assert summary["rows"] == weights.sum()
        assert summary["accuracy"] == pytest.approx(matrix.trace() / weights.sum(), abs=5.01e-7)
        p, r, f, support = precision_recall_fscore_support(y, pred, labels=labels, sample_weight=weights, zero_division=0)
        for i, k in enumerate(names):
            predicted = matrix[:, i].sum()
            assert classes[k]["support"] == support[i]
            for metric, value, den in (("precision", p[i], predicted), ("recall", r[i], support[i]),
                                       ("f1-score", f[i], predicted + support[i])):
                assert classes[k][metric] == (None if robot and not den else pytest.approx(value))


def check_faults(entry, actual, pred, other, weights, normal, include):
    def count(mask):
        return weights[mask & include].sum()
    n = count(actual != normal)
    assert entry["support"] == n
    assert entry["resolved_to_correct"] == count((pred == normal) & (other == actual))
    assert entry["resolved_to_wrong"] == count((pred == normal) & (other != normal) & (other != actual))
    assert entry["new_misses"] == count((pred != normal) & (other == normal))
    for mode, v in zip(MODES, (pred, other)):
        miss = count(v == normal)
        correct = count(v == actual)
        wrong = n - miss - correct
        assert entry[mode] == dict(correct=correct, wrong_type=wrong, miss=miss,
                                   wrong_type_rate=wrong / n if n else None)


@pytest.mark.parametrize("index", [0, 1])
def test_by_robot_and_actual_fault(index):
    plan = read(CURRENT / "run_plan.json")
    part, names = plan["partitions"][index], plan["class_order"]
    pair = read(CURRENT / "paired_counts.json")["partitions"][index]
    rows = read(CURRENT / f"split-{part['split_seed']}/weight_partition.json")["experiments"]
    n = names.index("정상")
    assert set(pair["by_robot"]) == set(part["holdout_assets"])
    assert pair["both_metrics_reproduced"] and pair["holdout_index_sha256"] == part["holdout_index_sha256"]
    for robot, entries in pair["by_robot"].items():
        check_metrics(rows, entries, names, robot)
        y, b, c, w = np.array(entries).T
        check_faults(pair["robot_fault_totals"][robot], y, b, c, w, n, y != n)
        assert pair["sensitivity"]["transitions_by_robot"][robot]["changed"] == w[b != c].sum()
    entries = np.array([r for values in pair["by_robot"].values() for r in values])
    y, b, c, w = entries.T
    # Aggregate across robots before checking the full sparse prediction keys.
    keys, inv = np.unique(entries[:, :3], axis=0, return_inverse=True)
    merged = np.column_stack((keys, np.bincount(inv.reshape(-1), weights=w).astype(int)))
    check_metrics(rows, merged, names)
    check_faults(pair["fault_outcomes"]["all_faults"], y, b, c, w, n, y != n)
    for i, k in enumerate(names):
        if i != n:
            check_faults(pair["fault_outcomes"]["by_actual"][k], y, b, c, w, n, y == i)


@pytest.mark.parametrize("index", [0, 1])
def test_leave_one_out_and_transitions(index):
    pairs = read(CURRENT / "paired_counts.json")
    names = pairs["class_order"]
    pair = pairs["partitions"][index]
    n, results = names.index("정상"), pair["sensitivity"]
    assert set(results["exclude_one"]) == set(pair["by_robot"])
    for omit, result in [(None, results["full"]), *results["exclude_one"].items()]:
        robots = sorted(set(pair["by_robot"]) - {omit})
        assert result["robots"] == robots
        y, b, c, w = np.array([r for k in robots for r in pair["by_robot"][k]]).T
        assert result["rows"] == w.sum() and result["absent_classes"] == [k for i, k in enumerate(names) if i not in y]
        normal = y == n
        assert result["normal_rows"] == w[normal].sum() and result["fault_rows"] == w[~normal].sum()
        t = result["transitions"]
        assert t["changed"] == w[b != c].sum()
        assert t["miss_resolved"] == w[~normal & (b == n) & (c != n)].sum()
        assert t["miss_resolved_to_correct_type"] == w[~normal & (b == n) & (c == y)].sum()
        assert t["miss_new"] == w[~normal & (b != n) & (c == n)].sum()
        assert t["false_alarm_resolved"] == w[normal & (b != n) & (c == n)].sum()
        assert t["false_alarm_new"] == w[normal & (b == n) & (c != n)].sum()
        for mode, pred in zip(MODES, (b, c)):
            m = result[mode]
            _, _, f1, support = precision_recall_fscore_support(
                y, pred, labels=np.arange(9), sample_weight=w, zero_division=0)
            assert m["macro_f1"] == pytest.approx(f1.mean(), abs=1e-14)
            assert m["accuracy"] == pytest.approx(w[y == pred].sum() / w.sum(), abs=1e-14)
            for i, k in enumerate(names):
                key = "control_f1" if mode == "control" else "candidate_f1"
                assert result["per_class"][k][key] == pytest.approx(f1[i], abs=1e-14)
                assert result["per_class"][k]["support"] == support[i]
            for key, mask, denominator in (
                    ("normal_false_alarm", normal & (pred != n), w[normal].sum()),
                    ("fault_miss", ~normal & (pred == n), w[~normal].sum()),
                    ("wrong_fault_type", ~normal & (pred != n) & (pred != y), w[~normal].sum())):
                assert m[key + "_rows"] == w[mask].sum()
                assert m[key + "_rate"] == w[mask].sum() / denominator
        for key, change in result["delta"].items():
            assert change == pytest.approx(result["equal_runs"][key] - result["control"][key], abs=1e-14)
