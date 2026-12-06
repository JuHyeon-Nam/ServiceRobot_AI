"""Check published evidence consistency, not model reproduction or field accuracy."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

EVIDENCE = Path(__file__).resolve().parents[1] / "docs/experiments/diagnosis-benchmark-20261206"


@pytest.fixture(scope="module")
def recorded():
    return json.loads((EVIDENCE / "diagnostic_report.json").read_text())


def test_recorded_scope_and_grid_are_explicit(recorded):
    assert recorded["diagnostic_only"] and recorded["data_kind"] == "aihub_recorded"
    assert not recorded["automatic_selection"] and "selected_candidate" not in recorded
    assert not recorded["official_validation_evaluated"] and not recorded["operating_model_evaluated"]
    assert not recorded["promotion"]["eligible"] and not recorded["promotion"]["automatic_promotion"]
    budget = recorded["budget"]
    assert budget["rounds"] == 80 and not budget["early_stopping"] and not budget["fit_eval_set"]
    assert budget["planned_fits"] == len(recorded["experiments"]) == 12
    combinations = {(row["normal_ratio"], row["weight_mode"]) for row in recorded["experiments"]}
    assert combinations == {(r, w) for r in (None, 2, 3, 5)
                            for w in ("unweighted", "sqrt_balanced", "balanced")}
    split = recorded["split"]
    assert split["seed"] == 42
    assert len(split["fit_assets"]) == 18 and len(split["holdout_assets"]) == 5
    assert not set(split["fit_assets"]) & set(split["holdout_assets"])
    support = split["holdout_support"]
    assert not support["sufficient_support"] and support["issues"]
    assert support["policy"] == {"min_rows_per_class": 20, "min_assets_per_class": 2}


def test_recorded_hash_chain_and_source_scope(recorded):
    metadata_bytes = (EVIDENCE / "dataset_metadata.json").read_bytes()
    metadata = json.loads(metadata_bytes)
    verification = json.loads((EVIDENCE / "dataset_verification.json").read_text())
    assert hashlib.sha256(metadata_bytes).hexdigest() == recorded["lineage_sha256"]["dataset_metadata"]
    assert verification["dataset_sha256"] == recorded["lineage_sha256"]["training_windows"]
    assert verification["metadata_sha256"] == recorded["lineage_sha256"]["dataset_metadata"]
    assert recorded["input_hashes_unchanged"] and verification["crc_ok"]
    assert verification["rows"] == 807665 and verification["robots"] == 23
    assert not metadata["build_scope"]["official_validation_read"]
    assert not metadata["history_policy"]["unassigned_targets_created"]
    assert not metadata["history_policy"]["unassigned_context_used"]
    assert len(metadata["history_policy"]["training_archives"]) == 50
    assert metadata["sequence_audit"]["max_gap_seconds"] == 60
    assert metadata["encoding_audit"]["source_sha256"] == recorded["lineage_sha256"]["serving_dataset_metadata"]
    for name, support in verification["class_support"].items():
        fit = recorded["split"]["fit_support"][name]
        holdout = recorded["split"]["holdout_support"]["per_class"][name]
        assert fit["rows"] + holdout["rows"] == support["rows"]
        assert fit["assets"] + holdout["assets"] == support["assets"]


def test_all_published_scores_match_count_matrices(recorded):
    for row in recorded["experiments"]:
        metrics = row["holdout_metrics"]
        names = metrics["class_order"]
        cm = np.array(metrics["confusion_matrix"])
        assert cm.shape == (9, 9) and cm.dtype.kind in "iu" and (cm >= 0).all()
        support, predicted = cm.sum(axis=1), cm.sum(axis=0)
        assert int(cm.sum()) == metrics["rows"] == 169445
        precision = np.divide(cm.diagonal(), predicted, out=np.zeros(9), where=predicted != 0)
        recall = cm.diagonal() / support
        f1 = 2 * cm.diagonal() / (support + predicted)
        assert metrics["accuracy"] == pytest.approx(cm.trace() / cm.sum(), abs=5.1e-7)
        assert metrics["macro_f1"] == pytest.approx(f1.mean(), abs=5.1e-7)
        normal = names.index("정상")
        false_alarms = support[normal] - cm[normal, normal]
        missed_faults = cm[:, normal].sum() - cm[normal, normal]
        assert metrics["normal_false_alarm_rate"] == pytest.approx(false_alarms / support[normal], abs=5.1e-7)
        assert metrics["fault_miss_rate"] == pytest.approx(missed_faults / (cm.sum() - support[normal]), abs=5.1e-7)
        for i, name in enumerate(names):
            actual = metrics["per_class"][name]
            assert actual["precision"] == pytest.approx(precision[i])
            assert actual["recall"] == pytest.approx(recall[i])
            assert actual["f1-score"] == pytest.approx(f1[i])
            assert actual["support"] == int(support[i])
        assets = metrics["asset_error_analysis"]
        assert set(assets["per_asset"]) == set(recorded["split"]["holdout_assets"])
        np.testing.assert_array_equal(sum(np.array(a["confusion_matrix"]) for a in assets["per_asset"].values()), cm)
        assert row["parameters"]["n_estimators"] == 80
        assert 0 < row["actual_iterations"] <= 80


def test_execution_log_matches_published_models(recorded):
    events = [json.loads(line) for line in (EVIDENCE / "training_events.jsonl").read_text().splitlines()]
    assert events[0]["event"] == "diagnostic_run_started"
    assert events[-1]["event"] == "diagnostic_run_completed"
    completed = [row for row in events if row["event"] == "diagnostic_fit_completed"]
    assert len(completed) == events[-1]["completed_fits"] == 12
    assert [row["candidate_id"] for row in completed] == [row["candidate_id"] for row in recorded["experiments"]]
    for event, report in zip(completed, recorded["experiments"]):
        assert {key: event[key] for key in report} == report
