"""Check public paired evidence without access to private Training windows or models."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from benchmark_centered import POLICIES, spec_hash
from diagnosis_evaluation import _classification_evidence
from diagnosis_features import CONTEXT_FIELDS, DYNAMIC_FIELDS, feature_policy_spec

BASE = ROOT / "docs/experiments/diagnosis-centered-20261215"
PREVIOUS = ROOT / "docs/experiments/diagnosis-hierarchy-20261214"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def events(folder):
    return [json.loads(line) for line in (folder / "training_events.jsonl").read_text().splitlines()]


@pytest.fixture(scope="module")
def report():
    return read(BASE / "centered_report.json")


def test_plan_and_policies_match_the_two_training_holdouts(report):
    plan = report["plan"]
    assert plan == read(BASE / "run_plan.json")
    assert plan["planned_fits"] == report["completed_fits"] == 4
    assert plan["training_seed"] == 42 and plan["rounds"] == 80
    assert plan["normal_ratio"] is None and plan["weight_mode"] == "sqrt_balanced"
    assert plan["weight_source"] == "fit_labels_only" and plan["context_encoding"] == "numeric"
    assert plan["data_kind"] == "aihub_recorded" and plan["reused_training_holdouts"]
    assert not any(plan[k] for k in ("early_stopping", "fit_eval_set", "policy_or_seed_search",
                                     "window_or_label_changed", "automatic_selection", "automatic_promotion"))
    assert report["input_hashes_unchanged"] and report["diagnostic_only"]
    assert not any(report[k] for k in ("official_validation_evaluated", "operating_model_evaluated",
                                       "automatic_selection", "automatic_promotion"))
    assert report["resources"]["loop_seconds"] > 0 and report["resources"]["process_lifetime_peak_rss_bytes"] > 0
    hashes = plan["lineage_sha256"]
    assert hashes["reference_report"] == digest(PREVIOUS / "hierarchy_report.json")
    old = read(PREVIOUS / "run_plan.json")
    for key in ("training_windows", "dataset_metadata", "serving_dataset_metadata", "serving_model_metadata"):
        assert hashes[key] == old["lineage_sha256"][key]
    assert list(plan["feature_policies"]) == list(POLICIES) == ["full", "window_centered_history"]
    for policy in POLICIES:
        spec = feature_policy_spec({"dyn": DYNAMIC_FIELDS, "stat": CONTEXT_FIELDS}, policy)
        assert spec == plan["feature_policies"][policy]
        assert spec_hash(spec) == plan["feature_policy_sha256"][policy]
    assert [p["split_seed"] for p in plan["partitions"]] == [100, 2026]
    assert [p["split_seed"] for p in report["completed_partitions"]] == [100, 2026]
    for part, previous in zip(plan["partitions"], old["partitions"]):
        assert {k: part[k] for k in previous} == previous
        assert part["fit_rows"] + part["holdout_rows"] == 807665
        assert not set(part["fit_assets"]) & set(part["holdout_assets"])
        assert len(part["fit_assets"] + part["holdout_assets"]) == 23
        assert not part["holdout_support"]["sufficient_support"]


def test_controls_and_each_saved_model_are_bound_to_one_policy(report):
    plan = report["plan"]
    for item, part in zip(report["completed_partitions"], plan["partitions"]):
        seed = item["split_seed"]
        old_path = PREVIOUS / f"split-{seed}/hierarchy_partition.json"
        assert digest(old_path) == plan["lineage_sha256"][f"reference_split_{seed}"]
        old = read(old_path)
        flat = old["models"][0]
        assert flat["role"] == "flat" and part["reference_flat_metrics_sha256"] == spec_hash(old["flat_metrics"])
        assert part["fit_labels_sha256"] == flat["fit_labels_sha256"]
        assert part["sample_weight_sha256"] == flat["sample_weight"]["sha256"]
        path = BASE / item["report_file"]
        assert path == BASE / f"split-{seed}/centered_partition.json" and digest(path) == item["report_sha256"]
        child = read(path)
        assert child["split"] == part and len(child["experiments"]) == 2
        assert item["flat_metrics_reproduced"] == (child["experiments"][0]["holdout_metrics"] == old["flat_metrics"])
        for policy, row in zip(POLICIES, child["experiments"]):
            assert row["feature_policy"] == plan["feature_policies"][policy]
            assert row["feature_policy_sha256"] == plan["feature_policy_sha256"][policy]
            assert row["parameters"] == plan["parameters"] == flat["parameters"]
            assert row["actual_iterations"] == 80 and row["reloaded_scores_match"]
            assert row["diagnostic_only"] and not row["automatic_promotion"]
            assert row["class_order"] == row["holdout_metrics"]["class_order"] == flat["class_order"]
            assert row["model_file"] == f"{policy}.lgb.txt" and len(bytes.fromhex(row["model_sha256"])) == 32
            sidecar = path.parent / f"{policy}.json"
            assert digest(sidecar) == row["manifest_sha256"]
            assert all(row[k] == v for k, v in read(sidecar).items())
            assert all(row[k] == part[k] for k in ("fit_index_sha256", "fit_labels_sha256", "sample_weight_sha256"))
            assert row["holdout_metrics"]["macro_f1"] == item["macro_f1"][policy]


def test_per_robot_and_class_rates_reconstruct_from_counts(report):
    for item in report["completed_partitions"]:
        child = read(BASE / item["report_file"])
        for row in child["experiments"]:
            metrics = row["holdout_metrics"]
            counts, errors = _classification_evidence(metrics)
            assert counts and not errors
            names = metrics["class_order"]
            normal = names.index("정상")
            totals = np.asarray(metrics["confusion_matrix"])
            robots = metrics["asset_error_analysis"]["per_asset"]
            assert set(robots) == set(child["split"]["holdout_assets"]) == set(row["per_robot_class_metrics"])
            np.testing.assert_array_equal(sum(np.asarray(r["confusion_matrix"]) for r in robots.values()), totals)
            for robot, summary in [*robots.items(), (None, metrics["asset_error_analysis"]["overall"])]:
                cm = np.asarray(summary["confusion_matrix"])
                assert cm.shape == (9, 9) and cm.dtype.kind in "iu" and (cm >= 0).all()
                if robot is None:
                    np.testing.assert_array_equal(cm, totals)
                assert cm.sum() == summary["rows"]
                assert cm[normal].sum() - cm[normal, normal] == summary["normal_false_alarm_rows"]
                assert cm[:, normal].sum() - cm[normal, normal] == summary["fault_miss_rows"]
                for key, denominator in [("normal_false_alarm", cm[normal].sum()),
                                         ("fault_miss", cm.sum() - cm[normal].sum())]:
                    rate = summary[f"{key}_rows"] / denominator if denominator else None
                    assert summary[f"{key}_rate"] == (pytest.approx(rate, abs=5.01e-7) if denominator else None)
                classes = metrics["per_class"] if robot is None else row["per_robot_class_metrics"][robot]
                for i, name in enumerate(names):
                    n, m, tp = cm[i].sum(), cm[:, i].sum(), cm[i, i]
                    actual = classes[name]
                    assert actual["support"] == n
                    if robot is not None:
                        assert actual["predicted"] == m
                    for key, num, den in (("precision", tp, m), ("recall", tp, n), ("f1-score", 2 * tp, n + m)):
                        undefined = 0 if robot is None else None
                        assert actual[key] == (pytest.approx(num / den) if den else undefined)


def test_predeclared_order_and_complete_event_stream(report):
    log = events(BASE)
    assert [r["event"] for r in log] == ["run_started", "partition_completed", "partition_completed", "run_completed"]
    assert log[0]["plan_sha256"] == digest(BASE / "run_plan.json")
    assert log[-1]["completed_fits"] == 4
    timeline = [report["plan"]["created_at_utc"], log[0]["time_utc"]]
    for item, end in zip(report["completed_partitions"], log[1:3]):
        assert {k: end[k] for k in item} == item
        path = BASE / item["report_file"]
        records = events(path.parent)
        assert [r["event"] for r in records] == ["fit_started", "fit_completed"] * 2
        for row, start, done in zip(read(path)["experiments"], records[::2], records[1::2]):
            assert start["policy"] == done["policy"] == row["feature_policy"]["policy"]
            assert start["feature_policy_sha256"] == row["feature_policy_sha256"]
            assert done["model_sha256"] == row["model_sha256"]
            assert done["macro_f1"] == row["holdout_metrics"]["macro_f1"]
            timeline.extend([start["time_utc"], done["time_utc"]])
        timeline.append(end["time_utc"])
    timeline.extend([report["completed_at_utc"], log[-1]["time_utc"]])
    times = [datetime.fromisoformat(stamp) for stamp in timeline]
    assert times == sorted(times)
    assert (BASE / "training.log").read_text().count("policy=") == 4


def paired_cube(table, names, before, after):
    assert set(table) == set(names)
    n, normal = len(names), names.index("정상")
    cube = np.zeros((n, n, n), dtype=np.int64)
    for i, name in enumerate(names):
        row, matrix = table[name], cube[i]
        for change in row["changed_predictions"]:
            a, b = names.index(change["from"]), names.index(change["to"])
            assert a != b and not matrix[a, b] and type(change["rows"]) is int and change["rows"] > 0
            matrix[a, b] = change["rows"]
        assert matrix[:, i].sum() == row["corrected_type"]
        assert matrix[i].sum() == row["lost_correct_type"]
        assert matrix[:, normal].sum() == row["changed_to_normal"]
        assert matrix[normal].sum() == row["changed_from_normal"]
        unchanged = before[i] - matrix.sum(axis=1)
        assert (unchanged >= 0).all() and unchanged.sum() == row["same_prediction"]
        np.fill_diagonal(matrix, unchanged)
        assert matrix.sum() == row["support"]
    np.testing.assert_array_equal(cube.sum(axis=2), before)
    np.testing.assert_array_equal(cube.sum(axis=1), after)
    return cube


def test_paired_changes_reconstruct_both_confusion_matrices_by_robot(report):
    audit = read(BASE / "transitions.json")
    assert audit["source_sha256"] == digest(BASE / "centered_report.json")
    assert (audit["from_policy"], audit["to_policy"]) == tuple(POLICIES)
    assert audit["unit"] == "paired_training_holdout_windows" and audit["data_kind"] == "aihub_recorded"
    assert audit["additional_fits"] == 0 and not audit["independent_evaluation"] and not audit["automatic_promotion"]
    assert [p["split_seed"] for p in audit["partitions"]] == [100, 2026]
    for paired, part in zip(audit["partitions"], report["completed_partitions"]):
        child = read(BASE / part["report_file"])
        split, rows = child["split"], child["experiments"]
        assert paired["rows"] == split["holdout_rows"] and paired["all_marginals_match"]
        assert paired["holdout_index_sha256"] == split["holdout_index_sha256"]
        assert paired["model_sha256"] == {r["feature_policy"]["policy"]: r["model_sha256"] for r in rows}
        assert set(paired["per_robot"]) == set(split["holdout_assets"])
        names = rows[0]["class_order"]
        metrics = [r["holdout_metrics"] for r in rows]
        total = paired_cube(paired["per_actual_class"], names, *(np.array(m["confusion_matrix"]) for m in metrics))
        robots = np.zeros_like(total)
        for robot, table in paired["per_robot"].items():
            pair = [np.array(m["asset_error_analysis"]["per_asset"][robot]["confusion_matrix"]) for m in metrics]
            robots += paired_cube(table, names, *pair)
        np.testing.assert_array_equal(robots, total)
