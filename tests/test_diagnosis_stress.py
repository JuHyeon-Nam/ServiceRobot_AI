"""Synthetic checks for partition stress tests, not field performance evidence."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import benchmark_diagnosis as diagnostic
import stress_diagnosis as stress
from diagnosis_evaluation import asset_error_analysis, classification_metrics

SERVING = ROOT / "data/processed"


@pytest.fixture
def prepared(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    meta = json.loads((SERVING / "enhanced_meta.json").read_text())
    (data / "enhanced_meta.json").write_text(json.dumps(meta))
    per_robot = np.repeat(np.arange(9), [25 if i == meta["err_map"]["정상"] else 2 for i in range(9)])
    labels = np.tile(per_robot, 6)
    rng = np.random.default_rng(12)
    np.savez_compressed(data / "enhanced_train.npz", X=rng.normal(size=(len(labels), 30, 7)).astype("f4"),
                        S=np.zeros((len(labels), 9), dtype="f4"), y=labels,
                        groups=np.repeat([f"robot-{i}" for i in range(6)], len(per_robot)))
    reference = tmp_path / "reference"
    diagnostic.benchmark(data, reference, SERVING, rounds=1, normal_ratios=(None,),
                          weight_modes=("unweighted",), data_kind="synthetic_fixture")
    return data, reference / "diagnostic_report.json"


def test_native_stress_records_plan_before_fixed_seed_fits(prepared, tmp_path, monkeypatch):
    data, reference = prepared
    output = tmp_path / "stress"
    original = diagnostic.lgb.LGBMClassifier.fit
    fits = []

    def fit(model, *args, **kwargs):
        plan = json.loads((output / "run_plan.json").read_text())
        assert plan["training_seed"] == model.get_params()["random_state"] == 42
        assert set(kwargs) == {"sample_weight"}
        fits.append(len(args[0]))
        return original(model, *args, **kwargs)

    monkeypatch.setattr(diagnostic.lgb.LGBMClassifier, "fit", fit)
    before = {p: diagnostic.file_sha256(p) for p in (*data.iterdir(), SERVING / "robot_pdm_enhanced.txt")}
    report = stress.stress(data, output, SERVING, reference, rounds=2, data_kind="synthetic_fixture")
    assert report["diagnostic_only"] and not report["automatic_selection"]
    assert not report["official_validation_evaluated"] and not report["automatic_promotion"]
    plan = report["plan"]
    assert plan == json.loads((output / "run_plan.json").read_text())
    assert report["completed_fits"] == len(fits) == plan["unique_new_partitions"] * 4
    assert plan["unique_new_partitions"] > 0
    assert not plan["replacement_seed_search"] and not plan["partition_scores_used"]
    for partition in report["completed_partitions"]:
        path = output / partition["report_file"]
        assert diagnostic.file_sha256(path) == partition["report_sha256"]
        child = json.loads(path.read_text())
        assert child["split"]["seed"] == partition["split_seed"]
        assert child["split"]["training_seed"] == 42
        assert child["budget"]["normal_ratios"] == [None, 3]
        assert child["budget"]["weight_modes"] == ["unweighted", "sqrt_balanced"]
        assert not child["split"]["holdout_support"]["sufficient_support"]
        assert not set(child["split"]["fit_assets"]) & set(child["split"]["holdout_assets"])
    assert before == {p: diagnostic.file_sha256(p) for p in before}
    assert report == json.loads((output / "stress_report.json").read_text())


def test_duplicate_partitions_are_skipped_without_replacement(monkeypatch):
    labels = np.tile(np.arange(2), 4)
    groups = np.repeat(["a", "b", "c", "d"], 2)
    calls = []

    def split(labels, groups, seed, **kwargs):
        calls.append(seed)
        holdout = np.array([0, 1]) if seed == 100 else np.array([2, 3])
        return np.setdiff1d(np.arange(8), holdout), holdout

    monkeypatch.setattr(stress, "asset_holdout", split)
    plan = stress.partition_plan(labels, groups, ["fault", "정상"], (100, 2026, 7), ["a"])
    assert calls == [100, 2026, 7]
    assert [p["status"] for p in plan["partitions"]] == ["duplicate_skipped", "planned", "duplicate_skipped"]
    assert [p.get("duplicate_of") for p in plan["partitions"]] == ["reference", None, 2026]
    assert plan["unique_new_partitions"] == 1


def test_unavailable_partition_is_recorded_not_replaced(monkeypatch):
    def unavailable(*args, **kwargs):
        raise ValueError("insufficient class robots")

    monkeypatch.setattr(stress, "asset_holdout", unavailable)
    plan = stress.partition_plan(np.array([0, 1]), np.array(["a", "b"]), ["fault", "정상"], (100,), ["a"])
    assert plan["partitions"] == [{"split_seed": 100, "status": "unavailable", "detail": "insufficient class robots"}]
    assert plan["unique_new_partitions"] == 0


def test_unique_holdouts_can_overlap_and_are_not_disjoint_folds(monkeypatch):
    labels, groups = np.tile([0, 1], 4), np.repeat(["a", "b", "c", "d"], 2)

    def split(labels, groups, seed, **kwargs):
        holdout = np.array([2, 3, 4, 5]) if seed == 100 else np.array([4, 5, 6, 7])
        return np.setdiff1d(np.arange(8), holdout), holdout

    monkeypatch.setattr(stress, "asset_holdout", split)
    plan = stress.partition_plan(labels, groups, ["fault", "정상"], (100, 2026), ["a"])
    assert plan["unique_new_partitions"] == 2
    assert plan["pairwise_overlap"] == [{"left_seed": 100, "right_seed": 2026, "shared_holdout_assets": ["c"]}]


def test_only_reference_partition_does_not_fit(prepared, tmp_path, monkeypatch):
    data, reference = prepared
    monkeypatch.setattr(stress, "benchmark", lambda *a, **kw: pytest.fail("duplicate fit"))
    report = stress.stress(data, tmp_path / "duplicate", SERVING, reference, split_seeds=(42,), rounds=1)
    assert report["completed_fits"] == 0 and not report["completed_partitions"]
    assert report["plan"]["partitions"][0]["duplicate_of"] == "reference"


@pytest.mark.parametrize("kwargs", [
    {"split_seeds": ()}, {"split_seeds": (True,)}, {"split_seeds": (-1,)},
    {"split_seeds": (2**32 - 63,)}, {"split_seeds": (100, 100)}, {"split_seeds": ([1],)},
    {"rounds": True}, {"rounds": 0}, {"rounds": 1.5}, {"data_kind": "fake"},
])
def test_bad_configuration_stops_before_input_reads(tmp_path, monkeypatch, kwargs):
    monkeypatch.setattr(stress, "file_sha256", lambda *a: pytest.fail("unexpected read"))
    with pytest.raises(ValueError):
        stress.stress(tmp_path / "data", tmp_path / "out", SERVING, tmp_path / "reference", **kwargs)
    assert not (tmp_path / "out").exists()


def test_reference_hash_mismatch_stops_before_features(prepared, tmp_path, monkeypatch):
    data, reference = prepared
    report = json.loads(reference.read_text())
    report["lineage_sha256"]["training_windows"] = "0" * 64
    reference.write_text(json.dumps(report))
    monkeypatch.setattr(stress, "load_dataset", lambda *a, **kw: pytest.fail("unexpected load"))
    output = tmp_path / "mismatch"
    with pytest.raises(ValueError, match="same Training"):
        stress.stress(data, output, SERVING, reference)
    assert not output.exists()


def test_failure_preserves_plan_without_final_report(prepared, tmp_path, monkeypatch):
    data, reference = prepared
    output = tmp_path / "failed"

    def fail(*args, **kwargs):
        assert (output / "run_plan.json").is_file()
        raise RuntimeError("fit failed")

    monkeypatch.setattr(stress, "benchmark", fail)
    with pytest.raises(RuntimeError, match="fit failed"):
        stress.stress(data, output, SERVING, reference, rounds=1)
    assert not (output / "stress_report.json").exists()
    events = [json.loads(line) for line in (output / "training_events.jsonl").read_text().splitlines()]
    assert events[-1]["event"] == "stress_run_failed"
    with pytest.raises(ValueError, match="new directory"):
        stress.stress(data, output, SERVING, reference, rounds=1)


def test_input_change_does_not_publish_complete_report(prepared, tmp_path, monkeypatch):
    data, reference = prepared
    output = tmp_path / "changed"
    original = stress.benchmark

    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        reference.write_text(reference.read_text() + " ")
        return result

    monkeypatch.setattr(stress, "benchmark", mutate)
    with pytest.raises(ValueError, match="inputs changed"):
        stress.stress(data, output, SERVING, reference, rounds=1)
    assert not (output / "stress_report.json").exists()


def metric_fixture(predicted):
    y = np.array([0, 0, 0, 1])
    metrics = classification_metrics(y, np.eye(2)[predicted], ["E-INF-E", "정상"])
    metrics["asset_error_analysis"] = asset_error_analysis(
        y, np.array(predicted), np.array(["a", "a", "b", "b"]), metrics["class_order"])
    return metrics


def test_error_concentration_counts_and_null_denominators():
    review = stress.focus_error_concentration(metric_fixture([1, 1, 1, 1]))
    assert review["missed_as_normal_rows"] == 3
    assert review["per_asset"][0]["asset"] == "a"
    assert review["per_asset"][0]["share_of_class_misses"] == pytest.approx(2 / 3)
    assert not review["causal_claim"]
    zero = stress.focus_error_concentration(metric_fixture([0, 0, 0, 1]))
    assert all(r["share_of_class_misses"] is None for r in zero["per_asset"])


@pytest.mark.parametrize("value", [-1, True, 0.5])
def test_invalid_matrix_counts_are_rejected(value):
    metrics = metric_fixture([1, 1, 1, 1])
    metrics["confusion_matrix"][0][0] = value
    with pytest.raises(ValueError, match="integer"):
        stress.focus_error_concentration(metrics)


def test_wrong_robot_matrix_sum_is_rejected():
    metrics = metric_fixture([1, 1, 1, 1])
    metrics["asset_error_analysis"]["per_asset"]["a"]["confusion_matrix"][0][1] -= 1
    with pytest.raises(ValueError, match="do not sum"):
        stress.focus_error_concentration(metrics)


@pytest.mark.parametrize("class_name", ["missing", "정상"])
def test_focus_requires_a_declared_fault(class_name):
    with pytest.raises(ValueError, match="declared fault"):
        stress.focus_error_concentration(metric_fixture([1, 1, 1, 1]), class_name)
