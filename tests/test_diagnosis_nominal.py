"""Synthetic paired native fits; these scores are not AI-Hub performance evidence."""
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import benchmark_diagnosis as diagnostic
import compare_diagnosis_nominal as nominal
from diagnosis_nominal import context_encoding_spec, nominal_review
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
    labels = np.tile(np.repeat(np.arange(9), 10), 6)
    groups = np.repeat([f"robot-{i}" for i in range(6)], 90)
    rng = np.random.default_rng(18)
    contexts = np.zeros((len(labels), 9), dtype="f4")
    contexts[:, 7] = rng.integers(0, 5, len(labels))
    contexts[:, 8] = rng.integers(0, 11, len(labels))
    np.savez_compressed(data / "enhanced_train.npz", X=rng.normal(size=(len(labels), 30, 7)).astype("f4"),
                        S=contexts, y=labels, groups=groups)
    folder = tmp_path / "reference"
    folder.mkdir()
    reports = []
    for seed in (100, 2026):
        diagnostic.benchmark(data, folder / f"split-{seed}", SERVING, rounds=2, seed=42, split_seed=seed,
                             normal_ratios=(None,), weight_modes=("sqrt_balanced",),
                             feature_policies=("full", "without_usage_context"), data_kind="synthetic_fixture")
        path = folder / f"split-{seed}/diagnostic_report.json"
        reports.append({"split_seed": seed, "report_file": f"split-{seed}/diagnostic_report.json",
                        "report_sha256": diagnostic.file_sha256(path)})
    reference = folder / "ablation_report.json"
    reference.write_text(json.dumps({"schema": "servicerobot.diagnosis.ablation_report.v1", "diagnostic_only": True,
        "plan": {"lineage_sha256": {"training_windows": diagnostic.file_sha256(data / "enhanced_train.npz"),
                                   "dataset_metadata": diagnostic.file_sha256(data / "enhanced_meta.json")}},
        "completed_partitions": reports}))
    return data, reference


def test_spec_targets_only_two_existing_nominal_context_columns(metadata):
    numeric = context_encoding_spec(metadata, "numeric")
    categorical = context_encoding_spec(metadata, "nominal_context")
    assert numeric["categorical_indices"] == []
    assert categorical["categorical_indices"] == [247, 248]
    assert categorical["categorical_names"] == ["context.deviceType", "context.mainState"]
    assert categorical["frozen_mappings"] == {"deviceType": metadata["devtype_map"], "mainState": metadata["mainstate_map"]}
    assert not any(categorical[k] for k in ("feature_values_modified", "vocabulary_fitted", "uses_labels", "serving_contract_modified"))


@pytest.mark.parametrize("kind", ["missing", "negative", "fractional", "bool", "noncontiguous", "duplicate", "oversized"])
def test_bad_metadata_is_never_silently_reencoded(metadata, kind):
    mapping = metadata["mainstate_map"]
    if kind == "missing":
        del metadata["mainstate_map"]
    elif kind == "oversized":
        metadata["mainstate_map"] = {str(i): i for i in range(257)}
    else:
        mapping["CHARGING"] = {"negative": -1, "fractional": .5, "bool": False,
                               "noncontiguous": 100, "duplicate": 1}[kind]
    with pytest.raises(ValueError):
        context_encoding_spec(metadata, "nominal_context")


def test_fit_coverage_does_not_learn_from_holdout_or_modify_values(metadata):
    contexts = np.zeros((4, 9), dtype="f4")
    contexts[:, 8] = [0, 1, 9, 10]
    fit, held = np.array([0, 1]), np.array([2, 3])
    before = contexts.copy()
    first = nominal_review(contexts, fit, held, metadata)
    assert first["fields"]["mainState"]["fit_code_rows"] == {"0": 1, "1": 1}
    assert first["fields"]["mainState"]["holdout_codes_absent_from_fit"] == [9, 10]
    assert first["fields"]["mainState"]["holdout_rows_with_codes_absent_from_fit"] == 2
    np.testing.assert_array_equal(before, contexts)
    contexts[2:, 8] = 2
    second = nominal_review(contexts, fit, held, metadata)
    assert first["fields"]["mainState"]["fit_code_rows"] == second["fields"]["mainState"]["fit_code_rows"]
    assert not second["uses_labels"] and not second["vocabulary_or_normalization_fitted"]


@pytest.mark.parametrize("value", [-1, .5, np.nan, np.inf, 11])
def test_invalid_sensor_codes_are_rejected_before_native_integer_cast(metadata, value):
    contexts = np.zeros((2, 9), dtype="f4")
    contexts[1, 8] = value
    with pytest.raises(ValueError, match="exact integer codes"):
        nominal_review(contexts, np.array([0]), np.array([1]), metadata)


@pytest.mark.parametrize("fit,held", [([0, 0], [1]), ([0], [0, 1]), ([], [0, 1]), ([0], [2])])
def test_review_rejects_invalid_partitions(metadata, fit, held):
    with pytest.raises(ValueError):
        nominal_review(np.zeros((2, 9), dtype="f4"), np.array(fit, dtype=int), np.array(held, dtype=int), metadata)


def test_native_four_fits_change_only_fit_categorical_declaration(prepared, tmp_path, monkeypatch):
    data, reference = prepared
    output = tmp_path / "nominal"
    original = lgb.LGBMClassifier.fit
    calls = []

    def track(model, features, labels, **kwargs):
        assert (output / "run_plan.json").exists()
        assert set(kwargs) in ({"sample_weight"}, {"sample_weight", "categorical_feature"})
        calls.append((features.to_numpy().copy(), features.index.to_numpy().copy(), labels.copy(),
                      kwargs["sample_weight"].copy(), kwargs.get("categorical_feature"), model.get_params()))
        result = original(model, features, labels, **kwargs)
        if "categorical_feature" in kwargs:
            assert model.booster_.params["categorical_column"] == [247, 248]
        return result

    original_load = diagnostic.load_dataset

    def training_only(path, **kwargs):
        assert path.name == "enhanced_train.npz"
        return original_load(path, **kwargs)

    monkeypatch.setattr(lgb.LGBMClassifier, "fit", track)
    monkeypatch.setattr(diagnostic, "load_dataset", training_only)
    protected = {p: diagnostic.file_sha256(p) for p in (*data.iterdir(), SERVING / "robot_pdm_enhanced.txt",
                                                       SERVING / "robot_pdm_enhanced_meta.json")}
    report = nominal.compare(data, output, SERVING, reference, rounds=2, data_kind="synthetic_fixture")
    assert report["completed_fits"] == report["plan"]["planned_fits"] == len(calls) == 4
    assert report["plan"] == json.loads((output / "run_plan.json").read_text())
    for a, b in ((0, 1), (2, 3)):
        for index in range(4):
            np.testing.assert_array_equal(calls[a][index], calls[b][index])
        assert calls[a][4] is None and calls[b][4] == [247, 248]
        assert calls[a][5] == calls[b][5]
    for part in report["completed_partitions"]:
        assert part["numeric_control_reproduces_previous_metrics"]
        child_path = output / part["report_file"]
        assert diagnostic.file_sha256(child_path) == part["report_sha256"]
        child = json.loads(child_path.read_text())
        numeric, categorical = child["experiments"]
        assert numeric["fit_arguments"] == {} and categorical["fit_arguments"] == {"categorical_feature": [247, 248]}
        assert [r["context_encoding"]["encoding"] for r in child["experiments"]] == ["numeric", "nominal_context"]
        with np.load(data / "enhanced_train.npz") as arrays:
            features = make_feature_matrix(arrays["X"], arrays["S"])
        for row in child["experiments"]:
            model_path = child_path.parent / row["model_file"]
            assert diagnostic.file_sha256(model_path) == row["model_sha256"]
            restored = lgb.Booster(model_str=model_path.read_text())
            assert restored.predict(features).shape == (len(features), 9)
    assert report["input_hashes_unchanged"] and report["diagnostic_only"]
    assert not any(report[k] for k in ("automatic_selection", "automatic_promotion",
                                      "official_validation_evaluated", "operating_model_evaluated"))
    assert protected == {p: diagnostic.file_sha256(p) for p in protected}


@pytest.mark.parametrize("kwargs", [
    {"context_encodings": ()}, {"context_encodings": ("nominal_context",)},
    {"context_encodings": ("numeric", "numeric")}, {"context_encodings": ("numeric", "unknown")},
    {"context_encodings": ("numeric", "nominal_context"), "feature_policies": ("full", "without_usage_context")},
])
def test_bad_encoding_config_stops_before_io(tmp_path, monkeypatch, kwargs):
    monkeypatch.setattr(diagnostic, "file_sha256", lambda *a: pytest.fail("unexpected read"))
    with pytest.raises(ValueError):
        diagnostic.benchmark(tmp_path / "data", tmp_path / "out", SERVING, **kwargs)


@pytest.mark.parametrize("kwargs", [{"rounds": 0}, {"rounds": True}, {"rounds": 81}, {"data_kind": "fake"}])
def test_bad_orchestrator_budget_stops_before_reads(tmp_path, monkeypatch, kwargs):
    monkeypatch.setattr(nominal, "file_sha256", lambda *a: pytest.fail("unexpected read"))
    with pytest.raises(ValueError):
        nominal.compare(tmp_path / "data", tmp_path / "out", SERVING, tmp_path / "ref", **kwargs)


@pytest.mark.parametrize("kind", ["input_hash", "partition", "path", "child_hash", "split_index"])
def test_tampered_reference_cannot_change_declared_scope(prepared, tmp_path, kind):
    data, reference = prepared
    value = json.loads(reference.read_text())
    if kind == "input_hash":
        value["plan"]["lineage_sha256"]["training_windows"] = "bad"
    elif kind == "partition":
        value["completed_partitions"].pop()
    elif kind == "path":
        value["completed_partitions"][0]["report_file"] = "../other.json"
    elif kind == "child_hash":
        value["completed_partitions"][0]["report_sha256"] = "bad"
    else:
        child = reference.parent / value["completed_partitions"][0]["report_file"]
        report = json.loads(child.read_text())
        report["split"]["fit_index_sha256"] = "bad"
        child.write_text(json.dumps(report))
        value["completed_partitions"][0]["report_sha256"] = diagnostic.file_sha256(child)
    reference.write_text(json.dumps(value))
    output = tmp_path / "wrong-ref"
    with pytest.raises(ValueError):
        nominal.compare(data, output, SERVING, reference, rounds=2)
    assert not output.exists()


def test_fit_failure_preserves_plan_and_failure_log(prepared, tmp_path, monkeypatch):
    data, reference = prepared
    output = tmp_path / "failed"

    def fail(*a, **kw):
        assert json.loads((output / "run_plan.json").read_text())["planned_fits"] == 4
        raise RuntimeError("fit failed")

    monkeypatch.setattr(nominal, "benchmark", fail)
    with pytest.raises(RuntimeError, match="fit failed"):
        nominal.compare(data, output, SERVING, reference, rounds=2)
    assert not (output / "nominal_report.json").exists()
    assert json.loads((output / "training_events.jsonl").read_text().splitlines()[-1])["event"] == "nominal_run_failed"
    with pytest.raises(ValueError, match="new directory"):
        nominal.compare(data, output, SERVING, reference, rounds=2)


def test_input_change_blocks_complete_report(prepared, tmp_path, monkeypatch):
    data, reference = prepared
    output = tmp_path / "changed"
    original = nominal.benchmark

    def mutate(*a, **kw):
        result = original(*a, **kw)
        reference.write_text(reference.read_text() + " ")
        return result

    monkeypatch.setattr(nominal, "benchmark", mutate)
    with pytest.raises(ValueError, match="inputs changed"):
        nominal.compare(data, output, SERVING, reference, rounds=2)
    assert not (output / "nominal_report.json").exists()
