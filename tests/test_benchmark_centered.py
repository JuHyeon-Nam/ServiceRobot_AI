"""Synthetic contracts only. The recorded experiment is verified separately."""
import json
from pathlib import Path
import shutil
import sys

import lightgbm as lgb
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import benchmark_centered as run
import benchmark_hierarchy as hierarchy
import diagnosis_features as policies
from audit_centered_transitions import audit, transitions
from diagnosis_features import CENTERED_HISTORY, apply_feature_policy, feature_policy_spec
from pdm_runtime import make_feature_matrix

SERVING = ROOT / "data/processed"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def metadata():
    return read(SERVING / "enhanced_meta.json")


def test_centers_time_major_history_only_including_last_batch(metadata, monkeypatch):
    raw = np.arange(7 * 30 * 7, dtype="f4").reshape(7, 30, 7)
    raw *= np.arange(1, 8, dtype="f4")
    full = make_feature_matrix(raw, np.zeros((7, 9), dtype="f4"))
    original = full.copy()
    full.flags.writeable = False
    spec = feature_policy_spec(metadata, CENTERED_HISTORY)
    assert spec["sensors"] == ["batteryLevel", "speed", "degree", "collision", "obstacle"]
    assert spec["mean_indices"] == [150, 151, 152, 153, 154]
    assert not spec["statistics_fitted"] and not spec["uses_labels"]
    monkeypatch.setattr(policies, "FEATURE_BATCH_ROWS", 3)
    monkeypatch.setattr(run, "FEATURE_BATCH_ROWS", 3)
    out = apply_feature_policy(full, spec)
    assert out.dtype == np.float32 and np.isfinite(out).all() and not np.shares_memory(full, out)
    assert full.tobytes() == original.tobytes()
    assert full[:, 150:].tobytes() == out[:, 150:].tobytes()
    assert (full[:, :150] != out[:, :150]).all()
    for i, sensor in enumerate([0, 1, 4, 5, 6]):
        history = raw[:, :, sensor]
        np.testing.assert_array_equal(full[:, 150 + i], history.mean(1))
        np.testing.assert_array_equal(out[:, i:150:5], history - history.mean(1, keepdims=True))
    indices = np.array([4, 6, 1, 0, 3, 2, 5])
    np.testing.assert_array_equal(run.policy_frame(full, indices, spec).to_numpy(), out[indices])
    np.testing.assert_array_equal(apply_feature_policy(full[::-1], spec), out[::-1])


def test_no_cross_row_statistics_or_implicit_mean_recomputation(metadata):
    rng = np.random.default_rng(4)
    a = rng.normal(size=(12, 249)).astype("f4")
    spec = feature_policy_spec(metadata, CENTERED_HISTORY)
    first = apply_feature_policy(a, spec)
    a[7:] += 20
    second = apply_feature_policy(a, spec)
    np.testing.assert_array_equal(first[:7], second[:7])
    np.testing.assert_array_equal(first[0, :150].reshape(30, 5), a[0, :150].reshape(30, 5) - a[0, 150:155])


@pytest.mark.parametrize("kind", ["shape", "dtype", "nan", "inf", "overflow", "wrong_order",
                                   "policy", "mean", "mask", "label", "not_dict"])
def test_rejects_bad_inputs_and_malformed_policy(metadata, kind):
    values = np.zeros((4, 249), dtype="f4")
    spec = feature_policy_spec(metadata, CENTERED_HISTORY)
    if kind == "shape":
        values = values[:, :248]
    elif kind == "dtype":
        values = values.astype("f8")
    elif kind in ("nan", "inf"):
        values[-1, -1] = float(kind)
    elif kind == "overflow":
        values[1, [0, 150]] = [np.finfo("f4").max, -np.finfo("f4").max]
    elif kind == "wrong_order":
        spec["sensors"].reverse()
    elif kind == "policy":
        spec["policy"] = "zscore"
    elif kind == "mean":
        spec["mean_indices"][0] = 155
    elif kind == "mask":
        spec["masked_indices"] = [243]
    elif kind == "label":
        spec["uses_labels"] = True
    else:
        spec = None
    before = values.tobytes()
    with pytest.raises(ValueError):
        apply_feature_policy(values, spec)
    assert before == values.tobytes()


@pytest.fixture(scope="module")
def fixture_source(tmp_path_factory):
    root = tmp_path_factory.mktemp("centered_source")
    data = root / "data"
    data.mkdir()
    meta = read(SERVING / "enhanced_meta.json")
    meta["window_contract"] = {"history": "30 observations before target", "context": "at target time"}
    run.write_json(data / "enhanced_meta.json", meta)
    rng = np.random.default_rng(27)
    labels = np.tile(np.repeat(np.arange(9), [4] * 8 + [23]), 8)
    groups = np.repeat([f"robot-{i}" for i in range(8)], 55)
    np.savez_compressed(data / "enhanced_train.npz", X=rng.normal(size=(len(labels), 30, 7)).astype("f4"),
                        S=rng.normal(size=(len(labels), 9)).astype("f4"), y=labels, groups=groups)
    # Generate small real native flat controls using the previous fit implementation.
    previous = root / "previous"
    previous.mkdir()
    names = list(run.validate_metadata_contract(meta, read(SERVING / "enhanced_meta.json"),
                                                 read(SERVING / "robot_pdm_enhanced_meta.json")))
    source = run.load_dataset(data / "enhanced_train.npz")
    hashes = {k: run.file_sha256(p) for k, p in {
        "training_windows": data / "enhanced_train.npz", "dataset_metadata": data / "enhanced_meta.json",
        "serving_dataset_metadata": SERVING / "enhanced_meta.json",
        "serving_model_metadata": SERVING / "robot_pdm_enhanced_meta.json"}.items()}
    plan = {"contract": hierarchy.hierarchy_spec(names), "lineage_sha256": hashes,
            "data_kind": "synthetic_fixture", "rounds": 2, "training_seed": 42,
            "weight_mode": "sqrt_balanced_per_head", "normal_ratio": None,
            "early_stopping": False, "fit_eval_set": False, "partitions": []}
    report = {"schema": "servicerobot.diagnosis.hierarchy_report.v1", "plan": plan,
              "diagnostic_only": True, "completed_fits": 6, "completed_partitions": [],
              "input_hashes_unchanged": True, "official_validation_evaluated": False,
              "operating_model_evaluated": False, "automatic_selection": False, "automatic_promotion": False}
    for seed in (100, 2026):
        folder = previous / f"split-{seed}"
        folder.mkdir()
        part, (fit, held, _) = run._partition(source, names, seed)
        plan["partitions"].append(part)
        features = run.pd.DataFrame(source["features"])
        model, row = hierarchy.fit_head(folder, "flat", features.iloc[fit], labels[fit], groups[fit], names, 2)
        metrics = hierarchy.metrics_with_assets(labels[held], model.predict_proba(features.iloc[held]), groups[held], names)
        path = folder / "hierarchy_partition.json"
        run.write_json(path, {"schema": "servicerobot.diagnosis.hierarchy_partition.v1", "contract": plan["contract"],
                              "split": part, "models": [row], "flat_metrics": metrics})
        report["completed_partitions"].append({"split_seed": seed, "report_sha256": run.file_sha256(path),
            "report_file": path.relative_to(previous).as_posix(), "flat_macro_f1": metrics["macro_f1"]})
    run.write_json(previous / "hierarchy_report.json", report)
    return root


@pytest.fixture
def args(fixture_source, tmp_path):
    root = shutil.copytree(fixture_source, tmp_path / "fixture")
    return dict(data_dir=root / "data", output=tmp_path / "output", serving_dir=SERVING,
                reference_report=root / "previous/hierarchy_report.json", data_kind="synthetic_fixture", rounds=2)


def test_paired_native_training_and_reload_use_the_declared_rows(args, monkeypatch):
    data = run.load_dataset(args["data_dir"] / "enhanced_train.npz")
    out = args["output"]
    calls, predicted = [], []
    fit = lgb.LGBMClassifier.fit
    predict = lgb.LGBMClassifier.predict_proba

    def observed(model, frame, labels, **kwargs):
        assert read(out / "run_plan.json")["planned_fits"] == 4
        assert set(kwargs) == {"sample_weight"}
        calls.append((frame.copy(), labels.copy(), kwargs["sample_weight"].copy()))
        return fit(model, frame, labels, **kwargs)

    def observe_prediction(model, frame, **kwargs):
        predicted.append(frame.copy())
        return predict(model, frame, **kwargs)

    monkeypatch.setattr(lgb.LGBMClassifier, "fit", observed)
    monkeypatch.setattr(lgb.LGBMClassifier, "predict_proba", observe_prediction)
    report = run.benchmark(**args)
    assert len(calls) == len(predicted) == report["completed_fits"] == 4
    assert report["plan"] == read(out / "run_plan.json")
    assert report["diagnostic_only"] and report["input_hashes_unchanged"]
    assert not any(report[k] for k in ("automatic_selection", "automatic_promotion",
                                       "official_validation_evaluated", "operating_model_evaluated"))
    for pos, part in enumerate(report["completed_partitions"]):
        assert part["flat_metrics_reproduced"]
        child = read(out / part["report_file"])
        fit_ids, held = run.asset_holdout(data["y"], data["groups"], part["split_seed"], require_all_classes=True)
        for i, (row, policy) in enumerate(zip(child["experiments"], run.POLICIES)):
            train, labels, weights = calls[2 * pos + i]
            eval_frame = predicted[2 * pos + i]
            np.testing.assert_array_equal(train.index, fit_ids)
            np.testing.assert_array_equal(eval_frame.index, held)
            np.testing.assert_array_equal(labels, data["y"][fit_ids])
            np.testing.assert_array_equal(weights, run.class_weights(labels, "sqrt_balanced"))
            assert row["feature_policy"]["policy"] == policy and row["reloaded_scores_match"]
            assert row["feature_policy_sha256"] == run.spec_hash(row["feature_policy"])
            expected = apply_feature_policy(data["features"], row["feature_policy"])
            np.testing.assert_array_equal(train.to_numpy(), expected[fit_ids])
            np.testing.assert_array_equal(eval_frame.to_numpy(), expected[held])
            assert set(row["per_robot_class_metrics"]) == set(data["groups"][held])
    with pytest.raises(ValueError, match="new directory"):
        run.benchmark(**args)


@pytest.mark.parametrize("kind", ["source", "rounds", "policy", "params", "indices", "labels", "weights",
                                   "metric", "path", "split_hash", "metadata", "window", "output", "symlink"])
def test_invalid_reference_or_scope_cannot_start_training(args, kind, monkeypatch):
    ref = args["reference_report"]
    parent = read(ref)
    item = parent["completed_partitions"][1]
    path = ref.parent / item["report_file"]
    child = read(path)
    flat = child["models"][0]
    if kind == "source":
        parent["plan"]["lineage_sha256"]["training_windows"] = "bad"
    elif kind == "rounds":
        args["data_kind"] = "aihub_recorded"
    elif kind == "policy":
        parent["plan"]["contract"]["feature_policy"] = "masked"
    elif kind == "params":
        flat["parameters"]["random_state"] = 777
    elif kind == "indices":
        child["split"]["holdout_index_sha256"] = "changed"
    elif kind == "labels":
        flat["fit_labels_sha256"] = "bad"
    elif kind == "weights":
        flat["sample_weight"]["sha256"] = "bad"
    elif kind == "metric":
        child["flat_metrics"]["macro_f1"] += 0.2
    elif kind == "path":
        item["report_file"] = "../outside.json"
    elif kind in ("metadata", "window"):
        file = args["data_dir"] / "enhanced_meta.json"
        meta = read(file)
        if kind == "metadata":
            meta["dyn"].reverse()
        else:
            meta["window_contract"]["context"] = "future"
        file.write_text(json.dumps(meta))
    elif kind == "output":
        args["output"] = args["data_dir"] / "overwrite"
    elif kind == "symlink":
        args["output"].symlink_to(args["data_dir"])
    path.write_text(json.dumps(child))
    item["report_sha256"] = "bad" if kind == "split_hash" else run.file_sha256(path)
    ref.write_text(json.dumps(parent))
    monkeypatch.setattr(run, "_fit", lambda *a: pytest.fail("must not train"))
    with pytest.raises(ValueError):
        run.benchmark(**args)
    assert not (args["output"] / "run_plan.json").exists()


def test_failure_preserves_plan_and_first_model(args, monkeypatch):
    original = run._fit

    def fail(*a):
        if a[-2]["policy"] == CENTERED_HISTORY:
            raise RuntimeError("fixture interruption")
        return original(*a)

    monkeypatch.setattr(run, "_fit", fail)
    with pytest.raises(RuntimeError, match="interruption"):
        run.benchmark(**args)
    out = args["output"]
    assert (out / "run_plan.json").is_file() and (out / "split-100/full.lgb.txt").is_file()
    assert not (out / "centered_report.json").exists()
    assert json.loads((out / "training_events.jsonl").read_text().splitlines()[-1])["event"] == "run_failed"
    with pytest.raises(ValueError, match="new directory"):
        run.benchmark(**args)


def test_paired_error_changes_distinguish_detection_and_type():
    rows, old, new = transitions([1, 1, 1, 1, 0], [2, 0, 1, 2, 0], [0, 1, 2, 2, 1], ["정상", "A", "B"])
    np.testing.assert_array_equal(old, [[1, 0, 0], [1, 1, 2], [0, 0, 0]])
    np.testing.assert_array_equal(new, [[0, 1, 0], [1, 1, 2], [0, 0, 0]])
    assert rows["A"] == {"support": 4, "same_prediction": 1, "corrected_type": 1, "lost_correct_type": 1,
                         "changed_to_normal": 1, "changed_from_normal": 1, "changed_predictions": [
                             {"from": "정상", "to": "A", "rows": 1}, {"from": "A", "to": "B", "rows": 1},
                             {"from": "B", "to": "정상", "rows": 1}]}
    assert rows["정상"]["changed_from_normal"] == 1 and rows["B"]["support"] == 0


@pytest.mark.parametrize("bad", [[-1], [2], [1.0], [[1]], [0, 1], []])
def test_malformed_paired_predictions_rejected(bad):
    with pytest.raises(ValueError, match="aligned"):
        transitions([0], bad, [1], ["A", "정상"])


def test_replay_does_not_fit_overwrite_or_accept_modified_inputs(args, monkeypatch):
    run.benchmark(**args)
    monkeypatch.setattr(lgb.LGBMClassifier, "fit", lambda *a, **kw: pytest.fail("unexpected fit"))
    data, folder = args["data_dir"], args["output"]
    path = folder / "transitions.json"
    result = audit(data, folder, path)
    assert result == read(path) and result["additional_fits"] == 0
    assert all(p["all_marginals_match"] for p in result["partitions"])
    for bad in (path, data / "overwrite.json", folder / "not-json"):
        with pytest.raises(ValueError, match="new separate"):
            audit(data, folder, bad)
    for file in (folder / "split-100/full.lgb.txt", folder / "split-2026/window_centered_history.json",
                 folder / "split-100/centered_partition.json", data / "enhanced_meta.json"):
        original = file.read_bytes()
        file.write_bytes(original + b" ")
        with pytest.raises(ValueError, match="mismatch|invalid centered"):
            audit(data, folder, folder / "invalid.json")
        file.write_bytes(original)
        assert not (folder / "invalid.json").exists()
    assert result == read(path)
