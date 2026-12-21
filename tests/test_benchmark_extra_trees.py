"""Synthetic fit, configuration and failure contracts; not performance evidence."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import benchmark_extra_trees as run
from benchmark_centered import _read
from diagnosis_evaluation import class_weights


def synthetic():
    names = _read(run.source.SERVING / "robot_pdm_enhanced_meta.json")["class_names"]
    spec = run.feature_policy_spec(_read(run.source.SERVING / "enhanced_meta.json"), "full")
    y = np.tile(np.arange(9), 96)
    g = np.repeat([f"robot{i}" for i in range(8)], 108)
    y[:9] = 8
    rng = np.random.default_rng(42)
    data = {"y": y, "groups": g, "X": rng.normal(size=(len(y), 30, 7)).astype("f4"),
            "S": rng.normal(size=(len(y), 9)).astype("f4")}
    held, fit = np.arange(648, len(y)), np.arange(648)
    old = {"split_seed": 100, "fit_assets": np.unique(g[fit]).tolist(), "holdout_assets": np.unique(g[held]).tolist(),
           "fit_rows": len(fit), "holdout_rows": len(held), "fit_index_sha256": run.array_hash(fit),
           "holdout_index_sha256": run.array_hash(held), "fit_labels_sha256": run.array_hash(y[fit]),
           "weight_sha256": {run.WEIGHT: run.array_hash(class_weights(y[fit], run.WEIGHT), "<f8")}}
    for k in ("reference_model", "reference_flat_metrics", "fit_assets", "fit_counts", "fit_robot_codes"):
        old[k + "_sha256"] = "synthetic"
    prior = {r: np.bincount(y[g == r])[:, None, None] for r in old["holdout_assets"]}
    plan = dict(class_order=names, feature_policy=spec, parameters=run.configurations(2), rounds=2,
                planned_fits=2, lineage_sha256={}, data_kind="synthetic_fixture")
    return plan, data, fit, old, prior


def tiny_plan():
    plan, data, fit, old, prior = synthetic()
    part, indices = run._partition(data, fit, old, plan["class_order"], prior)
    plan["partitions"] = [part]
    return plan, {}, data, {100: indices}


def test_single_toggle_and_fixed_budget():
    base, extra = run.configurations(80).values()
    assert base["n_estimators"] == 80 and base["random_state"] == 42 and base["n_jobs"] == 2
    assert "extra_seed" not in base and "extra_trees" not in base
    assert extra == {**base, "extra_trees": True}


@pytest.mark.parametrize("key", ["extra_trees", "seed", "num_threads", "num_iterations", "objective", "num_class"])
def test_reject_changed_native_settings(key):
    params = dict(extra_trees=True, seed=42, num_threads=2, num_iterations=80, objective="multiclass", num_class=9)
    run.check_native(params, run.CANDIDATE, 80, 9)
    params[key] = 1
    with pytest.raises(ValueError, match="native"):
        run.check_native(params, run.CANDIDATE, 80, 9)


@pytest.mark.parametrize("case", ["weights", "fit", "holdout", "labels", "counts", "robots"])
def test_reject_different_reference_before_fit(case):
    plan, data, fit, old, prior = synthetic()
    if case == "weights":
        old["weight_sha256"][run.WEIGHT] = "different"
    elif case == "fit":
        fit = fit[::-1]
    elif case == "holdout":
        old["holdout_index_sha256"] = "different"
    elif case == "labels":
        data["y"][1] = 0
    elif case == "counts":
        data["y"][-1] = 0
    else:
        old["fit_assets"].append(old["holdout_assets"][0])
    with pytest.raises(ValueError):
        run._partition(data, fit, old, plan["class_order"], prior)


@pytest.mark.parametrize("case", ["success", "features", "holdout", "weight", "second", "budget"])
def test_preserve_plan_and_reload_native_pair(tmp_path, monkeypatch, case):
    plan, paths, data, indices = tiny_plan()
    out = tmp_path / "audit"
    monkeypatch.setattr(run, "_prepare", lambda _: (plan, paths, data, indices))
    if case == "features":
        def changed(*args):
            plan["rounds"] = 3
            return np.zeros((len(data["y"]), 249))
        monkeypatch.setattr(run, "make_feature_matrix_batched", changed)
    elif case == "holdout":
        indices[100][1][0] += 1
    elif case == "weight":
        indices[100][2][0] += 1
    elif case == "budget":
        plan["parameters"][run.CANDIDATE]["extra_seed"] = 1
    elif case == "second":
        fit = run._fit

        def stop(folder, *args):
            if folder.name == run.CANDIDATE:
                raise ValueError("interrupted")
            return fit(folder, *args)
        monkeypatch.setattr(run, "_fit", stop)
    if case == "success":
        result = run.benchmark(tmp_path / "input", out)
        assert result["completed_fits"] == 2 and result["input_hashes_unchanged"]
        child = _read(out / "split-100/tree_partition.json")
        base, extra = (child["experiments"][k] for k in run.MODES)
        assert base["reloaded_scores_match"] and extra["reloaded_scores_match"]
        assert extra["native_parameters"] == {**base["native_parameters"], "extra_trees": True}
        assert base["sample_weight_sha256"] == extra["sample_weight_sha256"]
        assert not result["completed_partitions"][0]["control_model_reproduced"]
        assert not result["completed_partitions"][0]["control_metrics_reproduced"]
    else:
        with pytest.raises(ValueError):
            run.benchmark(tmp_path / "input", out)
        assert not (out / "tree_report.json").exists()
        assert json.loads((out / "training_events.jsonl").read_text().splitlines()[-1])["event"] == "run_failed"
        if case == "second":
            assert (out / "split-100/control/full.lgb.txt").is_file()
    frozen = (out / "run_plan.json").read_bytes()
    with pytest.raises(ValueError, match="new directory"):
        run.benchmark(tmp_path / "input", out)
    assert (out / "run_plan.json").read_bytes() == frozen
