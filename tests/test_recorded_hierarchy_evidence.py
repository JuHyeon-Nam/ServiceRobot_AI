"""Published hierarchy evidence checks; CI does not retrain on private robot data."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from diagnosis_evaluation import _classification_evidence
from diagnosis_hierarchy import hierarchy_spec

EVIDENCE = ROOT / "docs/experiments/diagnosis-hierarchy-20261214"
PREVIOUS = ROOT / "docs/experiments/diagnosis-nominal-20261213"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def recorded():
    return read(EVIDENCE / "hierarchy_report.json")


def test_fixed_plan_and_training_only_lineage(recorded):
    plan = recorded["plan"]
    assert plan == read(EVIDENCE / "run_plan.json")
    assert plan["rounds"] == 80 and plan["training_seed"] == 42 and plan["normal_ratio"] is None
    assert plan["weight_mode"] == "sqrt_balanced_per_head"
    assert plan["planned_fits"] == recorded["completed_fits"] == 6
    assert [p["split_seed"] for p in plan["partitions"]] == [100, 2026]
    assert plan["contract"] == hierarchy_spec(plan["contract"]["class_order"])
    assert len(plan["contract"]["class_order"]) == 9
    assert plan["previously_used_training_holdouts"]
    assert all(not plan[k] for k in ("early_stopping", "fit_eval_set", "policy_or_seed_search",
                                     "window_or_label_changed", "automatic_selection", "automatic_promotion"))
    assert digest(PREVIOUS / "nominal_report.json") == plan["lineage_sha256"]["reference_report"]
    previous = read(PREVIOUS / "nominal_report.json")["plan"]["lineage_sha256"]
    assert all(plan["lineage_sha256"][k] == previous[k] for k in ("training_windows", "dataset_metadata"))
    for seed in (100, 2026):
        assert digest(PREVIOUS / f"split-{seed}/diagnostic_report.json") == plan["lineage_sha256"][f"reference_split_{seed}"]
    assert recorded["input_hashes_unchanged"] and recorded["diagnostic_only"]
    assert all(not recorded[k] for k in ("official_validation_evaluated", "operating_model_evaluated",
                                         "automatic_selection", "automatic_promotion"))
    assert recorded["resources"]["elapsed_seconds"] > 0
    assert recorded["resources"]["process_lifetime_peak_rss_bytes"] > 0
    assert recorded["resources"]["rss_source"] == "resource.getrusage_RUSAGE_SELF"


def test_head_support_mapping_hashes_and_numeric_reference(recorded):
    verification = read(EVIDENCE / "artifact_verification.json")
    assert verification["report_sha256"] == digest(EVIDENCE / "hierarchy_report.json")
    assert verification["native_models_reloaded"] == 6 and verification["all_artifacts_matched"]
    assert not verification["independent_performance_recomputed"] and not verification["operating_model_read"]
    verified = {(v["split_seed"], v["role"]): v for v in verification["checks"]}
    assert len(verified) == 6
    for part, planned in zip(recorded["completed_partitions"], recorded["plan"]["partitions"]):
        path = EVIDENCE / part["report_file"]
        assert digest(path) == part["report_sha256"]
        child = read(path)
        assert child["split"] == planned and not planned["holdout_support"]["sufficient_support"]
        assert not set(planned["fit_assets"]) & set(planned["holdout_assets"])
        flat, binary, types = child["models"]
        assert [m["role"] for m in child["models"]] == ["flat", "binary", "fault_type"]
        assert flat["fit_rows"] == binary["fit_rows"] == planned["fit_rows"]
        assert flat["fit_index_sha256"] == binary["fit_index_sha256"] == planned["fit_index_sha256"]
        normal_rows = flat["fit_support"]["정상"]["rows"]
        assert binary["fit_support"]["정상"]["rows"] == normal_rows
        assert binary["fit_support"]["고장"]["rows"] == types["fit_rows"] == planned["fit_rows"] - normal_rows
        for name in types["class_order"]:
            assert types["fit_support"][name] == flat["fit_support"][name]
        for row in child["models"]:
            assert 1 <= row["actual_iterations"] <= row["parameters"]["n_estimators"] == 80
            assert row["parameters"]["random_state"] == 42
            assert row["sample_weight"]["source"] == "this_head_fit_labels_only"
            assert row["sample_weight"]["mean"] == pytest.approx(1)
            assert len(bytes.fromhex(row["model_sha256"])) == len(bytes.fromhex(row["sample_weight"]["sha256"])) == 32
            check = verified[(part["split_seed"], row["role"])]
            assert check["model_hash_verified"] and check["model_sha256"] == row["model_sha256"]
            assert check["model_feature_count"] == 249 and check["actual_iterations"] == row["actual_iterations"]
            assert check["models_per_iteration"] == {"flat": 9, "binary": 1, "fault_type": 8}[row["role"]]
        assert {k: v for k, v in binary["parameters"].items() if k != "objective"} == {
            k: v for k, v in flat["parameters"].items() if k != "objective"}
        assert types["parameters"] == flat["parameters"]
        previous = read(PREVIOUS / f"split-{part['split_seed']}/diagnostic_report.json")
        control = next(r for r in previous["experiments"] if r["candidate_id"] == "normal_all__sqrt_balanced")
        assert child["flat_control_reproduces_previous_metrics"] == (child["flat_metrics"] == control["holdout_metrics"])
        bundle_path = path.parent / child["bundle_file"]
        assert digest(bundle_path) == child["bundle_sha256"]
        bundle = read(bundle_path)
        assert bundle["contract"] == child["contract"] == recorded["plan"]["contract"]
        assert bundle["models"] == {"binary": binary, "fault_type": types}
        assert child["reloaded_bundle_scores_exactly_match"]


def test_final_and_binary_metrics_are_distinct_count_consistent_tasks(recorded):
    for part in recorded["completed_partitions"]:
        child = read(EVIDENCE / part["report_file"])
        for key in ("flat_metrics", "hierarchical_metrics", "binary_metrics"):
            metrics = child[key]
            evidence, errors = _classification_evidence(metrics)
            assert evidence and not errors
            cm = np.array(metrics["confusion_matrix"])
            assert cm.dtype.kind in "iu" and (cm >= 0).all() and cm.sum() == child["split"]["holdout_rows"]
            expected_classes = 2 if key == "binary_metrics" else 9
            assert cm.shape == (expected_classes, expected_classes)
            support, predicted = cm.sum(1), cm.sum(0)
            for i, name in enumerate(metrics["class_order"]):
                row = metrics["per_class"][name]
                assert row["support"] == support[i]
                assert row["precision"] == pytest.approx(cm[i, i] / predicted[i] if predicted[i] else 0)
                assert row["recall"] == pytest.approx(cm[i, i] / support[i])
                assert row["f1-score"] == pytest.approx(2 * cm[i, i] / (support[i] + predicted[i]))
            assets = metrics["asset_error_analysis"]["per_asset"]
            assert set(assets) == set(child["split"]["holdout_assets"])
            np.testing.assert_array_equal(sum(np.array(a["confusion_matrix"]) for a in assets.values()), cm)
        assert part["flat_macro_f1"] == child["flat_metrics"]["macro_f1"]
        assert part["hierarchical_macro_f1"] == child["hierarchical_metrics"]["macro_f1"]
        assert child["binary_metrics"]["class_order"] == ["정상", "고장"]
        assert 0 <= child["binary_fault_but_joint_normal_rows"] <= child["split"]["holdout_rows"]


def test_plan_logs_six_fits_and_completion_order(recorded):
    events = [json.loads(l) for l in (EVIDENCE / "training_events.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events] == ["hierarchy_run_started", "hierarchy_partition_completed",
                                           "hierarchy_partition_completed", "hierarchy_run_completed"]
    assert events[0]["plan"] == recorded["plan"] and events[-1]["completed_fits"] == 6
    start = datetime.fromisoformat(recorded["plan"]["created_at_utc"])
    for part in recorded["completed_partitions"]:
        folder = (EVIDENCE / part["report_file"]).parent
        rows = [json.loads(l) for l in (folder / "training_events.jsonl").read_text().splitlines()]
        assert [r["role"] for r in rows if r["event"] == "hierarchy_fit_started"] == ["flat", "binary", "fault_type"]
        completed = [r for r in rows if r["event"] == "hierarchy_fit_completed"]
        assert len(completed) == 3
        for event, model in zip(completed, read(folder / "hierarchy_partition.json")["models"]):
            assert {k: event[k] for k in model} == model
        times = [datetime.fromisoformat(r["time_utc"]) for r in rows]
        assert start <= times[0] and times == sorted(times)
    times = [datetime.fromisoformat(r["time_utc"]) for r in events]
    assert times == sorted(times) and datetime.fromisoformat(recorded["completed_at_utc"]) <= times[-1]
