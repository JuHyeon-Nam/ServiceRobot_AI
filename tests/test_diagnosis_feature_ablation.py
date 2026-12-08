"""Synthetic feature/layout/leakage checks, not robot performance evidence."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ablate_diagnosis as ablation
import benchmark_diagnosis as diagnostic
from diagnosis_evaluation import asset_holdout
from diagnosis_features import (CONTEXT_FIELDS, DYNAMIC_FIELDS, USAGE_FIELDS, apply_feature_policy,
                                context_review, feature_names, feature_policy_spec)
from pdm_runtime import make_feature_matrix

SERVING = ROOT / "data/processed"


@pytest.fixture
def metadata():
    return json.loads((SERVING / "enhanced_meta.json").read_text())


@pytest.fixture
def prepared(tmp_path, metadata):
    data = tmp_path / "data"
    data.mkdir()
    (data / "enhanced_meta.json").write_text(json.dumps(metadata))
    normal = metadata["err_map"]["정상"]
    per_robot = np.repeat(np.arange(9), [25 if i == normal else 2 for i in range(9)])
    y = np.tile(per_robot, 6)
    groups = np.repeat([f"robot-{i}" for i in range(6)], len(per_robot))
    rng = np.random.default_rng(12)
    contexts = np.zeros((len(y), 9), dtype="f4")
    contexts[:, 3:6] = rng.integers(1, 100, size=(len(y), 3))
    np.savez_compressed(data / "enhanced_train.npz", X=rng.normal(size=(len(y), 30, 7)).astype("f4"),
                        S=contexts, y=y, groups=groups)
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps({"schema": "servicerobot.diagnosis.stress_report.v1", "diagnostic_only": True,
        "plan": {"lineage_sha256": {"training_windows": diagnostic.file_sha256(data / "enhanced_train.npz"),
                                   "dataset_metadata": diagnostic.file_sha256(data / "enhanced_meta.json")}},
        "completed_partitions": [{"split_seed": seed, "holdout_assets": sorted(set(groups[
            asset_holdout(y, groups, seed, require_all_classes=True)[1]]))} for seed in (100, 2026)]}))
    return data, reference


def test_layout_matches_actual_runtime_positions(metadata):
    raw = np.arange(210, dtype="f4").reshape(1, 30, 7)
    contexts = np.arange(9, dtype="f4")[None]
    features = make_feature_matrix(raw, contexts)[0]
    names = feature_names(metadata)
    assert len(names) == len(set(names)) == len(features) == 249
    assert features[names.index("history.29.obstacle")] == raw[0, 29, 6]
    assert features[names.index("mean.speed")] == raw[0, :, 1].mean()
    assert features[names.index("std.degree")] == raw[0, :, 4].std()
    expected = raw[0, -10:, 0].mean() - raw[0, :10, 0].mean()
    assert features[names.index("delta.batteryLevel")] == expected
    assert features[names.index("fft.14.collision")] == pytest.approx(abs(np.fft.rfft(raw[0, :, 5]))[14])
    for i, name in enumerate(CONTEXT_FIELDS):
        assert features[names.index(f"context.{name}")] == i
    spec = feature_policy_spec(metadata, "without_usage_context")
    assert spec["masked_indices"] == [243, 244, 245]
    assert spec["masked_names"] == [f"context.{n}" for n in USAGE_FIELDS]


@pytest.mark.parametrize("key", ["dyn", "stat"])
def test_unknown_layout_is_rejected(metadata, key):
    metadata[key] = list(reversed(metadata[key]))
    with pytest.raises(ValueError, match="layout"):
        feature_policy_spec(metadata, "without_usage_context")


def test_mask_preserves_original_and_all_other_columns(metadata):
    original = np.arange(498, dtype="f4").reshape(2, 249)
    before = original.copy()
    spec = feature_policy_spec(metadata, "without_usage_context")
    masked = apply_feature_policy(original, spec)
    assert not np.shares_memory(masked, original)
    np.testing.assert_array_equal(original, before)
    np.testing.assert_array_equal(masked[:, [243, 244, 245]], 0)
    columns = np.setdiff1d(np.arange(249), [243, 244, 245])
    np.testing.assert_array_equal(masked[:, columns], original[:, columns])
    assert apply_feature_policy(original, feature_policy_spec(metadata, "full")) is original
    assert not spec["statistics_fitted"] and not spec["uses_labels"] and not spec["serving_contract_modified"]


@pytest.mark.parametrize("kind", ["shape", "dtype", "nan", "tampered_spec", "unknown"])
def test_bad_features_or_policy_cannot_silently_mask_other_columns(metadata, kind):
    matrix = np.zeros((2, 249), dtype="f4")
    spec = feature_policy_spec(metadata, "without_usage_context")
    if kind == "shape":
        matrix = matrix[:, :248]
    elif kind == "dtype":
        matrix = matrix.astype("f8")
    elif kind == "nan":
        matrix[0, 0] = np.nan
    elif kind == "tampered_spec":
        spec["masked_indices"] = [0]
    else:
        spec["policy"] = "unknown"
    with pytest.raises(ValueError):
        apply_feature_policy(matrix, spec)


def test_context_bounds_use_only_fit_and_missing_class_is_null(metadata):
    labels = np.array([8, 3, 8, 3, 8])
    groups = np.array(["fit", "fit", "held", "held", "empty-fault"])
    contexts = np.zeros((5, 9), dtype="f4")
    contexts[:, 3:6] = [[1, 2, 3], [2, 3, 4], [90, 100, 110], [900, 1000, 1100], [0, 0, 0]]
    fit = np.array([0, 1])
    names = [k for k, v in sorted(metadata["err_map"].items(), key=lambda pair: pair[1])]
    before = contexts.copy()
    report = context_review(contexts, labels, groups, fit, names, metadata)
    assert report["fit_bounds"]["batteryUse"] == {"min": 1, "max": 2}
    held = next(r for r in report["per_asset"] if r["asset"] == "held")
    assert held["classes"]["E-INF-E"]["usage"]["batteryUse"]["outside_fit_range_rows"] == 1
    absent = next(r for r in report["per_asset"] if r["asset"] == "empty-fault")
    assert absent["classes"]["E-INF-E"]["rows"] == 0
    assert absent["classes"]["E-INF-E"]["usage"]["batteryUse"] is None
    contexts[2:, 3:6] *= 100
    again = context_review(contexts, labels, groups, fit, names, metadata)
    assert again["fit_bounds"] == report["fit_bounds"]
    np.testing.assert_array_equal(contexts[:2], before[:2])
    assert not report["normalization_fitted"] and not report["feature_policy_selected_from_this_review"]


@pytest.mark.parametrize("kind", ["overlap", "nan", "bad_fit", "missing_id"])
def test_context_review_rejects_invalid_split_inputs(metadata, kind):
    labels, groups = np.array([8, 3]), np.array(["fit", "held"])
    contexts, fit = np.zeros((2, 9), dtype="f4"), np.array([0])
    if kind == "overlap":
        groups[:] = "same"
    elif kind == "nan":
        contexts[1, 3] = np.nan
    elif kind == "bad_fit":
        fit = np.array([0, 0])
    else:
        groups[1] = ""
    names = [k for k, v in sorted(metadata["err_map"].items(), key=lambda p: p[1])]
    with pytest.raises(ValueError):
        context_review(contexts, labels, groups, fit, names, metadata)


def test_native_paired_ablation_changes_only_three_columns(prepared, tmp_path, monkeypatch):
    data, reference = prepared
    output = tmp_path / "ablation"
    original_fit = diagnostic.lgb.LGBMClassifier.fit
    matrices, indices, weights = [], [], []

    def fit(model, features, labels, **kwargs):
        assert (output / "run_plan.json").exists() and (output / "context_review.json").exists()
        assert set(kwargs) == {"sample_weight"} and model.get_params()["random_state"] == 42
        matrices.append(features.to_numpy().copy())
        indices.append(features.index.to_numpy().copy())
        weights.append(kwargs["sample_weight"].copy())
        return original_fit(model, features, labels, **kwargs)

    monkeypatch.setattr(diagnostic.lgb.LGBMClassifier, "fit", fit)
    protected = {p: diagnostic.file_sha256(p) for p in (*data.iterdir(), SERVING / "robot_pdm_enhanced.txt")}
    report = ablation.ablate(data, output, SERVING, reference, rounds=2, data_kind="synthetic_fixture")
    assert report["completed_fits"] == len(matrices) == 4
    keep = np.setdiff1d(np.arange(249), [243, 244, 245])
    for baseline, masked in ((0, 1), (2, 3)):
        np.testing.assert_array_equal(indices[baseline], indices[masked])
        np.testing.assert_array_equal(weights[baseline], weights[masked])
        np.testing.assert_array_equal(matrices[baseline][:, keep], matrices[masked][:, keep])
        assert np.any(matrices[baseline][:, 243:246] != 0)
        np.testing.assert_array_equal(matrices[masked][:, 243:246], 0)
    assert report["plan"] == json.loads((output / "run_plan.json").read_text())
    assert report["plan"]["previously_used_training_partitions"]
    assert report["plan"]["baseline_retrained_for_paired_control"]
    assert not report["automatic_selection"] and not report["automatic_promotion"]
    assert not report["official_validation_evaluated"]
    assert protected == {p: diagnostic.file_sha256(p) for p in protected}
    assert report == json.loads((output / "ablation_report.json").read_text())
    for p in report["completed_partitions"]:
        assert diagnostic.file_sha256(output / p["report_file"]) == p["report_sha256"]
        rows = json.loads((output / p["report_file"]).read_text())["experiments"]
        assert [r["feature_policy"]["policy"] for r in rows] == ["full", "without_usage_context"]


@pytest.mark.parametrize("kwargs", [{"rounds": 0}, {"rounds": True}, {"rounds": .5}, {"data_kind": "fake"}])
def test_invalid_config_precedes_reads(tmp_path, monkeypatch, kwargs):
    monkeypatch.setattr(ablation, "file_sha256", lambda *a: pytest.fail("unexpected read"))
    with pytest.raises(ValueError):
        ablation.ablate(tmp_path / "data", tmp_path / "out", SERVING, tmp_path / "ref", **kwargs)


@pytest.mark.parametrize("kind", ["hash", "partition", "robot"])
def test_wrong_reference_cannot_change_ablation_scope(prepared, tmp_path, kind):
    data, reference = prepared
    value = json.loads(reference.read_text())
    if kind == "hash":
        value["plan"]["lineage_sha256"]["training_windows"] = "bad"
    elif kind == "partition":
        value["completed_partitions"].pop()
    else:
        value["completed_partitions"][0]["holdout_assets"] = ["invented"]
    reference.write_text(json.dumps(value))
    output = tmp_path / "wrong-ref"
    with pytest.raises(ValueError):
        ablation.ablate(data, output, SERVING, reference, rounds=1)
    assert not output.exists()


def test_failure_preserves_audit_and_plan_but_not_complete_report(prepared, tmp_path, monkeypatch):
    data, reference = prepared
    output = tmp_path / "failed"

    def fail(*a, **kw):
        assert (output / "context_review.json").exists()
        raise RuntimeError("fit failed")

    monkeypatch.setattr(ablation, "benchmark", fail)
    with pytest.raises(RuntimeError, match="fit failed"):
        ablation.ablate(data, output, SERVING, reference, rounds=1)
    assert not (output / "ablation_report.json").exists()
    assert (output / "run_plan.json").exists()
    assert json.loads((output / "training_events.jsonl").read_text().splitlines()[-1])["event"] == "ablation_run_failed"
    with pytest.raises(ValueError, match="new directory"):
        ablation.ablate(data, output, SERVING, reference, rounds=1)


def test_changed_input_cannot_publish_complete_report(prepared, tmp_path, monkeypatch):
    data, reference = prepared
    output = tmp_path / "changed"
    original = ablation.benchmark

    def mutate(*a, **kw):
        report = original(*a, **kw)
        reference.write_text(reference.read_text() + " ")
        return report

    monkeypatch.setattr(ablation, "benchmark", mutate)
    with pytest.raises(ValueError, match="inputs changed"):
        ablation.ablate(data, output, SERVING, reference, rounds=1)
    assert not (output / "ablation_report.json").exists()
