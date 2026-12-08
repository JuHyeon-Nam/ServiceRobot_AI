"""Synthetic integration checks, not measured robot diagnosis performance."""
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import benchmark_diagnosis as diagnostic
import train_diagnosis
from diagnosis_evaluation import asset_holdout, class_weights

SERVING = ROOT / "data/processed"


@pytest.fixture
def inputs(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    meta = json.loads((SERVING / "enhanced_meta.json").read_text())
    (data / "enhanced_meta.json").write_text(json.dumps(meta))
    normal = meta["err_map"]["정상"]
    labels = np.tile(np.repeat(np.arange(9), [25 if i == normal else 2 for i in range(9)]), 6)
    rng = np.random.default_rng(12)
    np.savez_compressed(data / "enhanced_train.npz", X=rng.normal(size=(len(labels), 30, 7)).astype("f4"),
                        S=np.zeros((len(labels), 9), dtype="f4"), y=labels,
                        groups=np.repeat([f"robot-{i}" for i in range(6)], 41))
    return data


def test_real_fixed_budget_fits_preserve_support_limits_and_shared_split(inputs, tmp_path, monkeypatch):
    original_fit = lgb.LGBMClassifier.fit
    calls = []

    def tracked_fit(model, features, labels, **kwargs):
        assert set(kwargs) == {"sample_weight"}  # No eval_set, callbacks or early stopping.
        calls.append((features.index.to_numpy(), labels.copy(), kwargs["sample_weight"].copy()))
        return original_fit(model, features, labels, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("official Validation / operating model / automatic selection must not be used")

    original_load = diagnostic.load_dataset

    def training_only(path, **kwargs):
        assert path.name == "enhanced_train.npz"
        return original_load(path, **kwargs)

    monkeypatch.setattr(lgb.LGBMClassifier, "fit", tracked_fit)
    monkeypatch.setattr(diagnostic, "load_dataset", training_only)
    monkeypatch.setattr(train_diagnosis, "load_booster", forbidden)
    monkeypatch.setattr(train_diagnosis, "select_candidate", forbidden)
    preserved = {path: diagnostic.file_sha256(path) for path in
                 (*inputs.iterdir(), SERVING / "robot_pdm_enhanced.txt", SERVING / "robot_pdm_enhanced_meta.json")}
    output = tmp_path / "results"
    report = diagnostic.benchmark(inputs, output, SERVING, rounds=2, data_kind="synthetic_fixture")
    assert len(calls) == len(report["experiments"]) == 12
    assert report["budget"]["rounds"] == 2
    assert report["diagnostic_only"] and not report["automatic_selection"]
    assert not report["official_validation_evaluated"] and not report["operating_model_evaluated"]
    assert not report["split"]["holdout_support"]["sufficient_support"]
    assert report["split"]["holdout_support"]["policy"]["min_rows_per_class"] == 20
    assert not report["promotion"]["eligible"] and "selected_candidate" not in report
    assert not set(report["split"]["fit_assets"]) & set(report["split"]["holdout_assets"])
    assert report["split"]["class_coverage_search"] == {
        "start_seed": 42, "max_attempts": 64,
        "criterion": "first_split_with_all_classes_on_both_sides", "model_scores_used": False}
    with np.load(inputs / "enhanced_train.npz") as raw:
        fit, holdout = asset_holdout(raw["y"], raw["groups"], 42, require_all_classes=True)
        for n, row in enumerate(report["experiments"]):
            expected = train_diagnosis.training_rows(raw["y"], fit, 8, 42, row["normal_ratio"])
            np.testing.assert_array_equal(calls[n][0], expected)
            np.testing.assert_allclose(calls[n][2], class_weights(calls[n][1], row["weight_mode"]))
            metrics = row["holdout_metrics"]
            assert metrics["rows"] == len(holdout)
            assert sum(map(sum, metrics["confusion_matrix"])) == len(holdout)
            assert metrics["asset_error_analysis"]["overall"]["confusion_matrix"] == metrics["confusion_matrix"]
            assert row["parameters"]["n_estimators"] == 2 and row["actual_iterations"] <= 2
            assert diagnostic.file_sha256(output / row["model_file"]) == row["model_sha256"]
            assert json.loads((output / f"{row['candidate_id']}.json").read_text()) == row
    assert report == json.loads((output / "diagnostic_report.json").read_text())
    assert report["input_hashes_unchanged"]
    assert preserved == {path: diagnostic.file_sha256(path) for path in preserved}
    assert not (output / "robot_pdm_enhanced.txt").exists()
    events = [json.loads(line) for line in (output / "training_events.jsonl").read_text().splitlines()]
    assert sum(e["event"] == "diagnostic_fit_completed" for e in events) == 12
    assert events[-1]["event"] == "diagnostic_run_completed"


@pytest.mark.parametrize("kwargs", [
    {"rounds": 0}, {"rounds": True}, {"rounds": 1.5}, {"seed": -1}, {"seed": False},
    {"normal_ratios": (None, 0)}, {"normal_ratios": (None, True)}, {"normal_ratios": (None, None)},
    {"normal_ratios": (2,)}, {"weight_modes": ("balanced",)},
    {"weight_modes": ("unweighted", "bad")}, {"data_kind": "fake"},
    {"split_seed": True}, {"split_seed": -1}, {"split_seed": 1.5}, {"split_seed": 2**32 - 63},
    {"feature_policies": ()}, {"feature_policies": ("without_usage_context",)},
    {"feature_policies": ("full", "full")}, {"feature_policies": ("full", "unknown")},
])
def test_invalid_configuration_stops_before_io(tmp_path, monkeypatch, kwargs):
    monkeypatch.setattr(diagnostic, "file_sha256", lambda *a: pytest.fail("unexpected input read"))
    with pytest.raises(ValueError):
        diagnostic.benchmark(tmp_path / "missing", tmp_path / "out", SERVING, **kwargs)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("kind", ["existing", "symlink", "nested_data", "data_parent", "serving"])
def test_output_is_protected_before_loading(inputs, tmp_path, monkeypatch, kind):
    output = tmp_path / "out"
    if kind == "existing":
        output.mkdir()
    elif kind == "symlink":
        target = tmp_path / "target"
        target.mkdir()
        output.symlink_to(target)
    elif kind == "nested_data":
        output = inputs / "out"
    elif kind == "data_parent":
        output = inputs.parent
    else:
        output = SERVING / "new-experiment"
    monkeypatch.setattr(diagnostic, "load_dataset", lambda *a, **kw: pytest.fail("unexpected load"))
    with pytest.raises(ValueError):
        diagnostic.benchmark(inputs, output, SERVING)


def test_regular_candidate_gate_still_blocks_insufficient_support(inputs, tmp_path):
    output = tmp_path / "regular"
    with pytest.raises(ValueError, match="insufficient selection support"):
        train_diagnosis.train_candidates(inputs, output, SERVING, rounds=2, selection_only=True,
                                        min_selection_rows=20, min_selection_assets=2)
    assert not output.exists()


def test_input_change_is_logged_and_never_publishes_complete_report(inputs, tmp_path, monkeypatch):
    original = lgb.LGBMClassifier.fit

    def mutate(model, *args, **kwargs):
        result = original(model, *args, **kwargs)
        path = inputs / "enhanced_meta.json"
        path.write_text(path.read_text() + " ")
        return result

    monkeypatch.setattr(lgb.LGBMClassifier, "fit", mutate)
    output = tmp_path / "changed"
    with pytest.raises(ValueError, match="inputs changed"):
        diagnostic.benchmark(inputs, output, SERVING, rounds=1, normal_ratios=(None,),
                             weight_modes=("unweighted",))
    assert not (output / "diagnostic_report.json").exists()
    events = [json.loads(line) for line in (output / "training_events.jsonl").read_text().splitlines()]
    assert events[-1]["event"] == "diagnostic_run_failed"
    assert (output / "normal_all__unweighted.json").exists()


def test_split_seed_is_separate_from_training_randomness(inputs, tmp_path, monkeypatch):
    calls = []
    original = diagnostic.asset_holdout

    def track(labels, groups, seed, **kwargs):
        calls.append(seed)
        return original(labels, groups, seed, **kwargs)

    monkeypatch.setattr(diagnostic, "asset_holdout", track)
    report = diagnostic.benchmark(inputs, tmp_path / "split-seed", SERVING, rounds=1,
                                   seed=42, split_seed=100, normal_ratios=(None,), weight_modes=("unweighted",))
    assert calls == [100]
    assert report["split"]["seed"] == 100 and report["split"]["training_seed"] == 42
    assert report["experiments"][0]["parameters"]["random_state"] == 42
