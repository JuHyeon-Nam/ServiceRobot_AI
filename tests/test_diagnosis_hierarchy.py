"""Synthetic native head/bundle checks, not measured robot diagnosis performance."""
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import benchmark_diagnosis as flat
import benchmark_hierarchy as experiment
from diagnosis_evaluation import class_weights
from diagnosis_hierarchy import compose_scores, head_targets, hierarchy_spec, load_bundle, predict_bundle

SERVING = ROOT / "data/processed"


@pytest.fixture
def prepared(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    metadata = json.loads((SERVING / "enhanced_meta.json").read_text())
    (data / "enhanced_meta.json").write_text(json.dumps(metadata))
    y = np.tile(np.repeat(np.arange(9), [3] * 8 + [25]), 6)
    rng = np.random.default_rng(4)
    contexts = np.zeros((len(y), 9), dtype="f4")
    contexts[:, 7] = rng.integers(0, 5, len(y))
    contexts[:, 8] = rng.integers(0, 11, len(y))
    np.savez_compressed(data / "enhanced_train.npz", X=rng.normal(size=(len(y), 30, 7)).astype("f4"),
                        S=contexts, y=y, groups=np.repeat([f"robot-{i}" for i in range(6)], 49))
    folder = tmp_path / "reference"
    folder.mkdir()
    parts = []
    for seed in (100, 2026):
        child = folder / f"split-{seed}"
        flat.benchmark(data, child, SERVING, rounds=2, split_seed=seed, normal_ratios=(None,),
                       weight_modes=("sqrt_balanced",), context_encodings=("numeric", "nominal_context"),
                       data_kind="synthetic_fixture")
        parts.append({"split_seed": seed, "report_file": f"split-{seed}/diagnostic_report.json",
                      "report_sha256": flat.file_sha256(child / "diagnostic_report.json")})
    reference = folder / "nominal_report.json"
    reference.write_text(json.dumps({"schema": "servicerobot.diagnosis.nominal_report.v1", "diagnostic_only": True,
        "plan": {"lineage_sha256": {"training_windows": flat.file_sha256(data / "enhanced_train.npz"),
                                   "dataset_metadata": flat.file_sha256(data / "enhanced_meta.json")}},
        "completed_partitions": parts}))
    return data, reference


@pytest.mark.parametrize("normal", [0, 3, 8])
def test_fusion_maps_original_classes_without_hard_gating(normal):
    names = [f"fault-{i}" for i in range(8)]
    names.insert(normal, "정상")
    spec = hierarchy_spec(names)
    labels = np.arange(9)
    before = labels.copy()
    binary_y, rows, local_y = head_targets(labels, spec)
    np.testing.assert_array_equal(rows, spec["fault_local_to_global"])
    np.testing.assert_array_equal(local_y, np.arange(8))
    assert binary_y[normal] == 0 and binary_y.sum() == 8
    np.testing.assert_array_equal(labels, before)
    binary = np.array([[.4, .6], [.1, .9]])
    conditional = np.full((2, 8), 1 / 8)
    conditional[1] = [1] + [0] * 7
    joint = compose_scores(binary, conditional, spec)
    np.testing.assert_allclose(joint.sum(axis=1), 1)
    np.testing.assert_allclose(joint[:, normal], [.4, .1])
    assert joint[0].argmax() == normal  # The binary head alone says fault.
    assert joint[1].argmax() == spec["fault_local_to_global"][0]
    np.testing.assert_array_equal(binary, [[.4, .6], [.1, .9]])
    assert not spec["calibration_fitted"] and not spec["serving_contract_modified"]


@pytest.mark.parametrize("kind", ["shape", "empty", "nan", "negative", "over_one", "not_normalized", "mapping"])
def test_invalid_score_contract_cannot_silently_fuse(kind):
    spec = hierarchy_spec(["fault-a", "정상", "fault-b"])
    binary, conditional = np.array([[.4, .6]]), np.array([[.25, .75]])
    if kind == "shape":
        conditional = np.ones((2, 2)) / 2
    elif kind == "empty":
        binary, conditional = binary[:0], conditional[:0]
    elif kind == "mapping":
        spec["fault_local_to_global"].reverse()
    else:
        binary[0, 1] = {"nan": np.nan, "negative": -.1, "over_one": 1.1, "not_normalized": .1}[kind]
    with pytest.raises(ValueError):
        compose_scores(binary, conditional, spec)


@pytest.mark.parametrize("names", [[], ["a", "b"], ["정상", "a", "a"], ["정상", " ", "b"]])
def test_invalid_class_contract_rejected(names):
    with pytest.raises(ValueError):
        hierarchy_spec(names)


def test_native_six_fits_are_fit_only_and_bundle_predictions_match(prepared, tmp_path, monkeypatch):
    data, reference = prepared
    output = tmp_path / "hierarchy"
    original_fit, original_predict = lgb.LGBMClassifier.fit, lgb.LGBMClassifier.predict_proba
    calls, predictions = [], []

    def fit(model, features, labels, **kwargs):
        assert json.loads((output / "run_plan.json").read_text())["planned_fits"] == 6
        assert set(kwargs) == {"sample_weight"}
        calls.append((features.index.to_numpy().copy(), features.to_numpy().copy(), labels.copy(), kwargs["sample_weight"].copy()))
        return original_fit(model, features, labels, **kwargs)

    def predict(model, features, **kwargs):
        predictions.append(features.index.to_numpy().copy())
        return original_predict(model, features, **kwargs)

    monkeypatch.setattr(lgb.LGBMClassifier, "fit", fit)
    monkeypatch.setattr(lgb.LGBMClassifier, "predict_proba", predict)
    original_load = experiment.load_dataset

    def training_only(path, **kwargs):
        assert path.name == "enhanced_train.npz"
        return original_load(path, **kwargs)

    monkeypatch.setattr(experiment, "load_dataset", training_only)
    protected = {p: flat.file_sha256(p) for p in (*data.iterdir(), SERVING / "robot_pdm_enhanced.txt",
                                                SERVING / "robot_pdm_enhanced_meta.json")}
    report = experiment.benchmark(data, output, SERVING, reference, rounds=2, data_kind="synthetic_fixture")
    assert report["completed_fits"] == len(calls) == len(predictions) == 6
    spec = report["plan"]["contract"]
    for start in (0, 3):
        baseline, binary, types = calls[start:start + 3]
        for i in (0, 1):
            np.testing.assert_array_equal(baseline[i], binary[i])
        binary_y, fault_rows, type_y = head_targets(baseline[2], spec)
        np.testing.assert_array_equal(binary[2], binary_y)
        np.testing.assert_array_equal(types[0], baseline[0][fault_rows])
        np.testing.assert_array_equal(types[1], baseline[1][fault_rows])
        np.testing.assert_array_equal(types[2], type_y)
        for call in (baseline, binary, types):
            np.testing.assert_array_equal(call[3], class_weights(call[2], "sqrt_balanced"))
        np.testing.assert_array_equal(predictions[start], predictions[start + 1])
        np.testing.assert_array_equal(predictions[start], predictions[start + 2])
        assert not set(predictions[start]) & set(baseline[0])
    for part in report["completed_partitions"]:
        path = output / part["report_file"]
        child = json.loads(path.read_text())
        assert flat.file_sha256(path) == part["report_sha256"]
        assert child["reloaded_bundle_scores_exactly_match"] and child["flat_control_reproduces_previous_metrics"]
        assert len(child["binary_metrics"]["class_order"]) == 2
        assert len(child["hierarchical_metrics"]["class_order"]) == 9
        assert not child["split"]["holdout_support"]["sufficient_support"]
        bundle = load_bundle(path.parent / "hierarchy_bundle.json")
        assert predict_bundle(bundle, calls[0][1][:1]).shape == (1, 9)
        for model in child["models"]:
            assert flat.file_sha256(path.parent / model["model_file"]) == model["model_sha256"]
    assert report["input_hashes_unchanged"] and report["diagnostic_only"]
    assert not any(report[k] for k in ("official_validation_evaluated", "operating_model_evaluated",
                                      "automatic_selection", "automatic_promotion"))
    assert report["resources"]["process_lifetime_peak_rss_bytes"] > 0
    assert protected == {p: flat.file_sha256(p) for p in protected}


@pytest.fixture
def trained(prepared, tmp_path):
    data, reference = prepared
    output = tmp_path / "trained"
    experiment.benchmark(data, output, SERVING, reference, rounds=2, data_kind="synthetic_fixture")
    return data, reference, output


@pytest.mark.parametrize("kind", ["hash", "path", "class_order", "iterations", "missing_head", "contract", "swapped"])
def test_bundle_rejects_tampering_and_wrong_native_heads(trained, kind):
    _, _, output = trained
    path = output / "split-100/hierarchy_bundle.json"
    value = json.loads(path.read_text())
    if kind == "hash":
        value["models"]["binary"]["model_sha256"] = "bad"
    elif kind == "path":
        value["models"]["binary"]["model_file"] = "../binary.lgb.txt"
    elif kind == "class_order":
        value["models"]["fault_type"]["class_order"].reverse()
    elif kind == "iterations":
        value["models"]["binary"]["actual_iterations"] = True
    elif kind == "missing_head":
        del value["models"]["binary"]
    elif kind == "contract":
        value["contract"]["fusion"] = "hard_gate"
    else:
        old = value["models"]["binary"]
        value["models"]["binary"] = {**value["models"]["fault_type"], "role": "binary", "class_order": old["class_order"]}
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        load_bundle(path)


@pytest.mark.parametrize("kwargs", [{"rounds": 0}, {"rounds": True}, {"rounds": 81}, {"data_kind": "fake"}])
def test_bad_config_precedes_reads(tmp_path, monkeypatch, kwargs):
    monkeypatch.setattr(experiment, "file_sha256", lambda *a: pytest.fail("unexpected read"))
    with pytest.raises(ValueError):
        experiment.benchmark(tmp_path / "data", tmp_path / "out", SERVING, tmp_path / "ref", **kwargs)


@pytest.mark.parametrize("kind", ["hash", "split", "path", "child_hash", "indices", "parameters"])
def test_reference_cannot_change_scope(prepared, tmp_path, kind):
    data, reference = prepared
    value = json.loads(reference.read_text())
    if kind == "hash":
        value["plan"]["lineage_sha256"]["training_windows"] = "bad"
    elif kind == "split":
        value["completed_partitions"].pop()
    elif kind == "path":
        value["completed_partitions"][0]["report_file"] = "../other.json"
    elif kind == "child_hash":
        value["completed_partitions"][0]["report_sha256"] = "bad"
    else:
        child = reference.parent / value["completed_partitions"][0]["report_file"]
        report = json.loads(child.read_text())
        if kind == "indices":
            report["split"]["fit_index_sha256"] = "bad"
        else:
            report["experiments"][0]["parameters"]["num_leaves"] = 2
        child.write_text(json.dumps(report))
        value["completed_partitions"][0]["report_sha256"] = flat.file_sha256(child)
    reference.write_text(json.dumps(value))
    output = tmp_path / "wrong"
    with pytest.raises(ValueError):
        experiment.benchmark(data, output, SERVING, reference, rounds=2)
    assert not output.exists()


def test_failure_preserves_plan_but_not_complete_report(prepared, tmp_path, monkeypatch):
    data, reference = prepared
    output = tmp_path / "failed"

    def fail(*a, **kw):
        assert (output / "run_plan.json").exists()
        raise RuntimeError("fit failed")

    monkeypatch.setattr(experiment, "fit_head", fail)
    with pytest.raises(RuntimeError, match="fit failed"):
        experiment.benchmark(data, output, SERVING, reference, rounds=2)
    assert not (output / "hierarchy_report.json").exists()
    assert json.loads((output / "training_events.jsonl").read_text().splitlines()[-1])["event"] == "hierarchy_run_failed"
    with pytest.raises(ValueError, match="new directory"):
        experiment.benchmark(data, output, SERVING, reference, rounds=2)


def test_input_change_rejects_complete_report(prepared, tmp_path, monkeypatch):
    data, reference = prepared
    original = experiment.fit_head

    def mutate(*a, **kw):
        result = original(*a, **kw)
        reference.write_text(reference.read_text() + " ")
        return result

    monkeypatch.setattr(experiment, "fit_head", mutate)
    output = tmp_path / "changed"
    with pytest.raises(ValueError, match="inputs changed"):
        experiment.benchmark(data, output, SERVING, reference, rounds=2)
    assert not (output / "hierarchy_report.json").exists()
