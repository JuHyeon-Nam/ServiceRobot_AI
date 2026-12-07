"""Published stress evidence consistency; not a reproduction or field-performance test."""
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

EVIDENCE = ROOT / "docs/experiments/diagnosis-stress-20261207"
REFERENCE = ROOT / "docs/experiments/diagnosis-benchmark-20261206"


@pytest.fixture(scope="module")
def report():
    return json.loads((EVIDENCE / "stress_report.json").read_text())


def test_stored_plan_and_hash_chain(report):
    plan = json.loads((EVIDENCE / "run_plan.json").read_text())
    assert plan == report["plan"]
    assert plan["training_seed"] == 42 and plan["rounds"] == 80
    assert [p["split_seed"] for p in plan["partitions"]] == [100, 2026]
    assert plan["unique_new_partitions"] == 2 and plan["requested_partitions"] == 2
    assert plan["planned_fits"] == report["completed_fits"] == 8
    assert not plan["replacement_seed_search"] and not plan["partition_scores_used"]
    hashes = plan["lineage_sha256"]
    assert hashes["reference_report"] == hashlib.sha256((REFERENCE / "diagnostic_report.json").read_bytes()).hexdigest()
    verified = json.loads((REFERENCE / "dataset_verification.json").read_text())
    assert hashes["training_windows"] == verified["dataset_sha256"]
    assert hashes["dataset_metadata"] == verified["metadata_sha256"]
    assert report["input_hashes_unchanged"]


def test_child_reports_scores_and_robot_focus_counts(report):
    for partition in report["completed_partitions"]:
        path = EVIDENCE / partition["report_file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == partition["report_sha256"]
        child = json.loads(path.read_text())
        assert child["split"]["seed"] == partition["split_seed"]
        assert child["split"]["training_seed"] == 42
        assert child["split"]["holdout_assets"] == partition["holdout_assets"]
        assert child["split"]["holdout_support"] == partition["holdout_support"]
        assert not set(child["split"]["fit_assets"]) & set(partition["holdout_assets"])
        assert len(child["experiments"]) == len(partition["experiments"]) == 4
        assert not child["budget"]["early_stopping"] and not child["budget"]["fit_eval_set"]
        for full, short in zip(child["experiments"], partition["experiments"]):
            metrics = full["holdout_metrics"]
            evidence, errors = _classification_evidence(metrics)
            assert evidence and not errors
            assert full["candidate_id"] == short["candidate_id"]
            assert full["parameters"]["random_state"] == 42 and full["actual_iterations"] == 80
            assert short["holdout_metrics"] == {k: metrics[k] for k in short["holdout_metrics"]}
            assert short["focus_errors"] == focus_error_concentration(metrics)
            cm = np.array(metrics["confusion_matrix"])
            support, predicted = cm.sum(axis=1), cm.sum(axis=0)
            for i, name in enumerate(metrics["class_order"]):
                row = metrics["per_class"][name]
                assert row["support"] == support[i] == partition["holdout_support"]["per_class"][name]["rows"]
                assert row["precision"] == pytest.approx(cm[i, i] / predicted[i] if predicted[i] else 0)
                assert row["recall"] == pytest.approx(cm[i, i] / support[i])
                assert row["f1-score"] == pytest.approx(2 * cm[i, i] / (support[i] + predicted[i]))


def test_execution_logs_match_predeclared_fits(report):
    events = [json.loads(line) for line in (EVIDENCE / "training_events.jsonl").read_text().splitlines()]
    assert events[0]["event"] == "stress_run_started" and events[-1]["event"] == "stress_run_completed"
    assert events[0]["plan"] == report["plan"] and events[-1]["completed_fits"] == 8
    created = datetime.fromisoformat(report["plan"]["created_at_utc"])
    for partition in report["completed_partitions"]:
        folder = (EVIDENCE / partition["report_file"]).parent
        child = [json.loads(line) for line in (folder / "training_events.jsonl").read_text().splitlines()]
        assert created <= datetime.fromisoformat(child[0]["time_utc"])
        assert child[-1]["event"] == "diagnostic_run_completed" and child[-1]["completed_fits"] == 4
        fits = [row for row in child if row["event"] == "diagnostic_fit_completed"]
        full = json.loads((folder / "diagnostic_report.json").read_text())["experiments"]
        assert len(fits) == len(full) == 4
        for event, model in zip(fits, full):
            assert {key: event[key] for key in model} == model


def test_overlap_and_support_limits_are_not_disguised_as_final_validation(report):
    assert report["diagnostic_only"] and not report["official_validation_evaluated"]
    assert not report["automatic_selection"] and not report["automatic_promotion"]
    assert "pooled_metrics" not in report and "selected_candidate" not in report
    assert report["plan"]["pairwise_overlap"] == [
        {"left_seed": 100, "right_seed": 2026, "shared_holdout_assets": ["청소로봇03"]}]
    assert all(not p["holdout_support"]["sufficient_support"] for p in report["completed_partitions"])
    second = json.loads((EVIDENCE / "split-2026/diagnostic_report.json").read_text())
    assert second["split"]["fit_support"]["E-INF-A"]["rows"] == 1
    assert second["split"]["holdout_support"]["per_class"]["E-INF-A"]["rows"] == 3147
