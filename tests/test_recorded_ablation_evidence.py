"""Published ablation consistency, not field accuracy or a raw-data reproduction."""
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
from stress_diagnosis import focus_error_concentration

EVIDENCE = ROOT / "docs/experiments/diagnosis-ablation-20261208"
PREVIOUS = ROOT / "docs/experiments/diagnosis-stress-20261207"


@pytest.fixture(scope="module")
def recorded():
    return json.loads((EVIDENCE / "ablation_report.json").read_text())


def test_ablation_plan_and_audit_hash_chain(recorded):
    plan = json.loads((EVIDENCE / "run_plan.json").read_text())
    assert plan == recorded["plan"]
    assert plan["training_seed"] == 42 and plan["rounds"] == 80
    assert plan["normal_ratio"] is None and plan["weight_mode"] == "sqrt_balanced"
    assert plan["planned_fits"] == recorded["completed_fits"] == 4
    assert plan["previously_used_training_partitions"] and plan["baseline_retrained_for_paired_control"]
    assert plan["policy_chosen_before_context_review"] and not plan["normalization_statistics_fitted"]
    assert hashlib.sha256((EVIDENCE / "context_review.json").read_bytes()).hexdigest() == recorded["context_review_sha256"]
    assert hashlib.sha256((PREVIOUS / "stress_report.json").read_bytes()).hexdigest() == plan["lineage_sha256"]["reference_report"]
    previous = json.loads((PREVIOUS / "stress_report.json").read_text())["plan"]["lineage_sha256"]
    for key in ("training_windows", "dataset_metadata"):
        assert previous[key] == plan["lineage_sha256"][key]
    assert recorded["input_hashes_unchanged"] and recorded["diagnostic_only"]
    assert not recorded["automatic_selection"] and not recorded["automatic_promotion"]
    assert not recorded["official_validation_evaluated"]


def test_paired_policies_and_all_count_metrics(recorded):
    for part in recorded["completed_partitions"]:
        path = EVIDENCE / part["report_file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == part["report_sha256"]
        child = json.loads(path.read_text())
        assert child["split"]["seed"] == part["split_seed"]
        assert child["split"]["training_seed"] == 42
        assert not child["split"]["holdout_support"]["sufficient_support"]
        full, masked = child["experiments"]
        assert full["feature_policy"]["masked_indices"] == []
        assert masked["feature_policy"]["masked_indices"] == [243, 244, 245]
        for key in ("fit_rows", "fit_support", "sample_weight", "parameters"):
            assert full[key] == masked[key]
        for row, short in zip(child["experiments"], part["experiments"]):
            assert row["actual_iterations"] == row["parameters"]["n_estimators"] == 80
            assert row["feature_policy"]["output_features"] == 249
            assert not row["feature_policy"]["statistics_fitted"]
            metrics = row["holdout_metrics"]
            evidence, errors = _classification_evidence(metrics)
            assert evidence and not errors
            assert short["focus_errors"] == focus_error_concentration(metrics)
            assert short["focus_class_metrics"] == metrics["per_class"]["E-INF-E"]
            assert short["holdout_metrics"] == {key: metrics[key] for key in short["holdout_metrics"]}
            cm = np.array(metrics["confusion_matrix"])
            support, predicted = cm.sum(axis=1), cm.sum(axis=0)
            for i, name in enumerate(metrics["class_order"]):
                per_class = metrics["per_class"][name]
                assert per_class["support"] == support[i]
                assert per_class["precision"] == pytest.approx(cm[i, i] / predicted[i] if predicted[i] else 0)
                assert per_class["recall"] == pytest.approx(cm[i, i] / support[i])
                assert per_class["f1-score"] == pytest.approx(2 * cm[i, i] / (support[i] + predicted[i]))


def test_controls_reproduce_previous_metrics_and_audit_keeps_absent_classes_null(recorded):
    reviews = json.loads((EVIDENCE / "context_review.json").read_text())
    for part in recorded["completed_partitions"]:
        seed = part["split_seed"]
        child = json.loads((EVIDENCE / part["report_file"]).read_text())
        previous = json.loads((PREVIOUS / f"split-{seed}/diagnostic_report.json").read_text())
        previous = next(row for row in previous["experiments"] if row["candidate_id"] == "normal_all__sqrt_balanced")
        assert child["experiments"][0]["holdout_metrics"] == previous["holdout_metrics"]
        review = reviews[str(seed)]
        assert review["fit_range_source"] == "all_fit_windows_only"
        assert not review["normalization_fitted"] and not review["feature_policy_selected_from_this_review"]
        assert not review["units_verified"] and not review["causal_claim"]
        robots = review["per_asset"]
        assert len(robots) == 23
        assert sorted(a["asset"] for a in robots if a["split"] == "holdout") == child["split"]["holdout_assets"]
        assert sum(a["classes"]["E-INF-E"]["rows"] for a in robots) == 14273
        for robot in robots:
            focus = robot["classes"]["E-INF-E"]
            if not focus["rows"]:
                assert all(value is None for value in focus["usage"].values())


def test_plan_audit_and_fit_log_order(recorded):
    events = [json.loads(line) for line in (EVIDENCE / "training_events.jsonl").read_text().splitlines()]
    assert events[0]["event"] == "ablation_run_started" and events[0]["plan"] == recorded["plan"]
    assert events[1]["event"] == "context_review_completed" and not events[1]["model_performance_evaluated"]
    assert events[-1]["event"] == "ablation_run_completed" and events[-1]["completed_fits"] == 4
    audit_time = datetime.fromisoformat(events[1]["time_utc"])
    for part in recorded["completed_partitions"]:
        folder = (EVIDENCE / part["report_file"]).parent
        rows = [json.loads(line) for line in (folder / "training_events.jsonl").read_text().splitlines()]
        assert audit_time <= datetime.fromisoformat(rows[0]["time_utc"])
        assert rows[-1]["event"] == "diagnostic_run_completed" and rows[-1]["completed_fits"] == 2
        completed = [r for r in rows if r["event"] == "diagnostic_fit_completed"]
        models = json.loads((folder / "diagnostic_report.json").read_text())["experiments"]
        assert len(completed) == len(models) == 2
        for event, model in zip(completed, models):
            assert {key: event[key] for key in model} == model
