"""Published paired-fit consistency; no private-data retraining is performed in CI."""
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

EVIDENCE = ROOT / "docs/experiments/diagnosis-nominal-20261213"
PREVIOUS = ROOT / "docs/experiments/diagnosis-ablation-20261208"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def recorded():
    return read(EVIDENCE / "nominal_report.json")


def test_predeclared_nominal_budget_and_reference_hash_chain(recorded):
    plan = recorded["plan"]
    assert plan == read(EVIDENCE / "run_plan.json")
    assert plan["rounds"] == 80 and plan["training_seed"] == 42
    assert plan["normal_ratio"] is None and plan["weight_mode"] == "sqrt_balanced"
    assert plan["feature_policy"] == "full" and plan["planned_fits"] == recorded["completed_fits"] == 4
    assert [p["split_seed"] for p in plan["partitions"]] == [100, 2026]
    assert plan["previously_used_training_partitions"] and plan["baseline_retrained_for_paired_control"]
    assert all(not plan[k] for k in ("early_stopping", "fit_eval_set", "window_or_label_changed",
                                     "policy_or_seed_search", "vocabulary_or_normalization_fitted"))
    assert list(plan["context_encodings"]) == ["numeric", "nominal_context"]
    assert plan["context_encodings"]["numeric"]["categorical_indices"] == []
    assert plan["context_encodings"]["nominal_context"]["categorical_indices"] == [247, 248]
    assert digest(PREVIOUS / "ablation_report.json") == plan["lineage_sha256"]["reference_report"]
    previous = read(PREVIOUS / "ablation_report.json")["plan"]["lineage_sha256"]
    assert all(plan["lineage_sha256"][k] == previous[k] for k in ("training_windows", "dataset_metadata"))
    for seed in (100, 2026):
        assert digest(PREVIOUS / f"split-{seed}/diagnostic_report.json") == plan["lineage_sha256"][f"reference_split_{seed}"]
    assert recorded["input_hashes_unchanged"] and recorded["diagnostic_only"]
    assert all(not recorded[k] for k in ("automatic_selection", "automatic_promotion",
                                         "official_validation_evaluated", "operating_model_evaluated"))


def test_paired_models_preserve_parameters_and_numeric_controls(recorded):
    verification = read(EVIDENCE / "artifact_verification.json")
    assert verification["report_sha256"] == digest(EVIDENCE / "nominal_report.json")
    assert verification["native_models_reloaded"] == 4 and verification["all_artifacts_matched"]
    assert not verification["model_performance_recomputed"] and not verification["operating_model_read"]
    verified = {(v["split_seed"], v["candidate_id"]): v for v in verification["checks"]}
    assert len(verified) == 4
    for part, planned in zip(recorded["completed_partitions"], recorded["plan"]["partitions"]):
        path = EVIDENCE / part["report_file"]
        assert digest(path) == part["report_sha256"]
        child = read(path)
        assert part["split_seed"] == planned["split_seed"] == child["split"]["seed"]
        for key in ("fit_assets", "holdout_assets", "fit_index_sha256", "holdout_index_sha256"):
            assert child["split"][key] == planned[key]
        assert child["split"]["training_seed"] == 42 and not child["split"]["holdout_support"]["sufficient_support"]
        assert not set(child["split"]["fit_assets"]) & set(child["split"]["holdout_assets"])
        numeric, nominal = child["experiments"]
        assert numeric["fit_arguments"] == {} and nominal["fit_arguments"] == {"categorical_feature": [247, 248]}
        assert [r["context_encoding"]["encoding"] for r in child["experiments"]] == ["numeric", "nominal_context"]
        for key in ("fit_rows", "fit_support", "sample_weight", "parameters", "feature_policy"):
            assert numeric[key] == nominal[key]
        assert all(not r["context_encoding"]["feature_values_modified"] for r in child["experiments"])
        previous = read(PREVIOUS / part["report_file"])
        control = next(r for r in previous["experiments"] if r["candidate_id"] == "normal_all__sqrt_balanced")
        reproduced = numeric["holdout_metrics"] == control["holdout_metrics"]
        assert part["numeric_control_reproduces_previous_metrics"] == reproduced
        for row in child["experiments"]:
            assert row["actual_iterations"] == row["parameters"]["n_estimators"] == 80
            assert row["feature_policy"]["masked_indices"] == []
            assert len(bytes.fromhex(row["model_sha256"])) == 32
            check = verified[(part["split_seed"], row["candidate_id"])]
            assert check["model_sha256"] == row["model_sha256"] and check["model_hash_verified"]
            assert check["model_feature_count"] == 249 and check["boosting_iterations"] == 80
            expected = row["fit_arguments"].get("categorical_feature", [])
            assert check["native_categorical_feature_indices"] == expected
            assert set(map(int, check["native_categorical_split_counts"])) <= set(expected)
            assert check["model_file_bytes"] > 0


def test_all_class_counts_and_fit_only_category_coverage(recorded):
    for part, planned in zip(recorded["completed_partitions"], recorded["plan"]["partitions"]):
        child = read(EVIDENCE / part["report_file"])
        review = child["nominal_review"]
        assert not review["uses_labels"] and not review["vocabulary_or_normalization_fitted"]
        assert not review["unseen_codes_remapped"]
        mappings = child["context_encodings"]["nominal_context"]["frozen_mappings"]
        for name, field in review["fields"].items():
            fit = {int(k): v for k, v in field["fit_code_rows"].items()}
            held = {int(k): v for k, v in field["holdout_code_rows"].items()}
            assert set(fit) | set(held) <= set(mappings[name].values())
            assert sum(fit.values()) == planned["fit_rows"] and sum(held.values()) == planned["holdout_rows"]
            assert field["holdout_codes_absent_from_fit"] == sorted(set(held) - set(fit))
            assert field["holdout_rows_with_codes_absent_from_fit"] == sum(v for k, v in held.items() if k not in fit)
        for row, short in zip(child["experiments"], part["experiments"]):
            metrics = row["holdout_metrics"]
            evidence, errors = _classification_evidence(metrics)
            assert evidence and not errors
            assert short["focus_errors"] == focus_error_concentration(metrics)
            assert short["focus_class_metrics"] == metrics["per_class"]["E-INF-E"]
            assert short["holdout_metrics"] == {k: metrics[k] for k in short["holdout_metrics"]}
            cm = np.array(metrics["confusion_matrix"])
            assert cm.dtype.kind in "iu" and (cm >= 0).all() and cm.sum() == planned["holdout_rows"]
            support, predicted = cm.sum(axis=1), cm.sum(axis=0)
            for i, name in enumerate(metrics["class_order"]):
                values = metrics["per_class"][name]
                assert values["support"] == support[i]
                assert values["precision"] == pytest.approx(cm[i, i] / predicted[i] if predicted[i] else 0)
                assert values["recall"] == pytest.approx(cm[i, i] / support[i])
                assert values["f1-score"] == pytest.approx(2 * cm[i, i] / (support[i] + predicted[i]))
            assets = metrics["asset_error_analysis"]["per_asset"]
            assert set(assets) == set(planned["holdout_assets"])
            np.testing.assert_array_equal(sum(np.array(a["confusion_matrix"]) for a in assets.values()), cm)


def test_plan_fit_completion_logs_remain_chronological(recorded):
    events = [json.loads(line) for line in (EVIDENCE / "training_events.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events] == ["nominal_run_started", "nominal_partition_completed",
                                           "nominal_partition_completed", "nominal_run_completed"]
    assert events[0]["plan"] == recorded["plan"] and events[-1]["completed_fits"] == 4
    start = datetime.fromisoformat(recorded["plan"]["created_at_utc"])
    for part in recorded["completed_partitions"]:
        folder = (EVIDENCE / part["report_file"]).parent
        rows = [json.loads(line) for line in (folder / "training_events.jsonl").read_text().splitlines()]
        assert start <= datetime.fromisoformat(rows[0]["time_utc"])
        assert rows[-1]["event"] == "diagnostic_run_completed" and rows[-1]["completed_fits"] == 2
        fits = [e for e in rows if e["event"] == "diagnostic_fit_completed"]
        assert len(fits) == 2
        for event, model in zip(fits, read(folder / "diagnostic_report.json")["experiments"]):
            assert {k: event[k] for k in model} == model
        times = [datetime.fromisoformat(r["time_utc"]) for r in rows]
        assert times == sorted(times)
    times = [datetime.fromisoformat(r["time_utc"]) for r in events]
    assert times == sorted(times)
    assert datetime.fromisoformat(recorded["completed_at_utc"]) <= times[-1]
