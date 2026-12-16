"""Synthetic fit-only weighting contracts. No recorded sensor files or operating models."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import benchmark_robot_weights as run
from diagnosis_evaluation import class_weights
from diagnosis_robot_weights import ADJUSTED, BASE, fit_robot_weights

SERVING = ROOT / "data/processed"


def test_weight_mass_is_conserved_after_clipping_including_normal():
    counts = [1000, 1, 1, 1, 1, 1]
    labels = np.repeat([0, 1, 2], [sum(counts), 8, 12])
    robots = np.r_[np.repeat(list("abcdef"), counts), np.repeat(["a", "b"], 4), np.repeat(["a"], 12)]
    names = ["정상", "A", "B"]
    weights, table = fit_robot_weights(labels, robots, names)
    base, candidate = weights[BASE], weights[ADJUSTED]
    np.testing.assert_array_equal(base, class_weights(labels, BASE))
    for i, name in enumerate(names):
        mask = labels == i
        assert candidate[mask].sum() == pytest.approx(base[mask].sum())
        assert table[name]["weight_after"] == pytest.approx(base[mask].sum())
        for robot, row in table[name]["per_robot"].items():
            rows = mask & (robots == robot)
            assert row["rows"] == rows.sum()
            assert row["weight_before"] == pytest.approx(base[rows].sum())
            assert row["weight_after"] == pytest.approx(candidate[rows].sum())
    assert np.isfinite(candidate).all() and (candidate > 0).all()
    np.testing.assert_array_equal(candidate[labels != 0], base[labels != 0])
    expected = np.repeat([0.5, 2.0], [1000, 5])
    np.testing.assert_allclose(candidate[:1005], base[:1005] * expected / expected.mean())
    assert table["정상"]["per_robot"]["b"]["multiplier"] > 2
    assert table["정상"]["max_share_after"] < table["정상"]["max_share_before"]


def test_order_and_nonfit_rows_do_not_determine_weights():
    y = np.array([0, 0, 1, 0, 1, 0, 1, 1])
    g = np.array(list("aabbbaac"))
    fit = np.array([0, 1, 2, 3, 4, 6])
    copy_y, copy_g = y.copy(), g.copy()
    first, _ = fit_robot_weights(y[fit], g[fit], ["A", "정상"])
    y[[5, 7]], g[[5, 7]] = [1, 0], ["x", "y"]
    order = [4, 0, 5, 2, 1, 3]
    second, _ = fit_robot_weights(y[fit[order]], g[fit[order]], ["A", "정상"])
    for key in (BASE, ADJUSTED):
        np.testing.assert_allclose(second[key], first[key][order], rtol=1e-14)
    np.testing.assert_array_equal(y[fit], copy_y[fit])
    np.testing.assert_array_equal(g[fit], copy_g[fit])


@pytest.mark.parametrize("y,g", [
    ([], []), ([1, 1], ["a", "b"]), ([-1, 0], ["a", "b"]), ([0, 2], ["a", "b"]),
    ([0, 1.0], ["a", "b"]), ([0, np.nan], ["a", "b"]), ([[0], [1]], ["a", "b"]),
    ([0, 1], [1, 2]), ([0, 1], ["a"]), ([0, 1], ["", "a"]), ([0, 1], ["a", " b"]),
    ([0, 1], ["null", "b"]), ([0, 1], ["NaN", "a"]), ([0, 1], [["a"], ["b"]]),
])
def test_invalid_inputs(y, g):
    with pytest.raises(ValueError):
        fit_robot_weights(y, g, ["A", "정상"])


def synthetic_parent(root, uniform):
    data, parent = root / "data", root / "previous"
    data.mkdir()
    parent.mkdir()
    meta = run._read(SERVING / "enhanced_meta.json")
    meta["window_contract"] = {"history": "30 observations before target", "context": "at target time"}
    run.write_json(data / "enhanced_meta.json", meta)
    names = run._read(SERVING / "robot_pdm_enhanced_meta.json")["class_names"]
    y = np.tile(np.arange(9), 64)
    groups = np.repeat([f"unit-{i}" for i in range(8)], 72)
    if not uniform:
        for i in range(8):
            y[72 * i:72 * i + 9 * i:9] = 8
    rng = np.random.default_rng(42)
    np.savez_compressed(data / "enhanced_train.npz", y=y, groups=groups,
                        X=rng.normal(size=(len(y), 30, 7)).astype("f4"), S=rng.normal(size=(len(y), 9)).astype("f4"))
    report = parent / "centered_report.json"
    inputs = run._inputs(data, SERVING, report)
    spec = run.feature_policy_spec(meta, "full")
    params = run.lgb.LGBMClassifier(**run.parameters(2, "multiclass")).get_params()
    plan = {"lineage_sha256": {k: run.file_sha256(p) for k, p in inputs.items() if not k.startswith("reference")},
            "data_kind": "synthetic_fixture", "training_seed": 42, "rounds": 2, "parameters": params,
            "normal_ratio": None, "early_stopping": False, "fit_eval_set": False, "context_encoding": "numeric",
            "reused_training_holdouts": True, "window_or_label_changed": False, "policy_or_seed_search": False,
            "weight_mode": BASE, "weight_source": "fit_labels_only", "partitions": [],
            "feature_policies": {"full": spec}, "feature_policy_sha256": {"full": run.spec_hash(spec)}}
    source = run.load_dataset(inputs["training_windows"])
    results = []
    for seed in run.SPLIT_SEEDS:
        folder = parent / f"split-{seed}"
        folder.mkdir()
        part, indices = run._partition(source, names, seed)
        fit, _, weights = indices
        part.update(fit_labels_sha256=run.array_hash(y[fit]), sample_weight_sha256=run.array_hash(weights, "<f8"))
        row = run._fit(folder, source["features"], source, names, part, indices, spec, params)
        part["reference_flat_metrics_sha256"] = run.spec_hash(row["holdout_metrics"])
        path = folder / "centered_partition.json"
        run.write_json(path, {"split": part, "experiments": [row]})
        plan["partitions"].append(part)
        results.append({"split_seed": seed, "flat_metrics_reproduced": True,
                        "report_file": path.relative_to(parent).as_posix(), "report_sha256": run.file_sha256(path),
                        "macro_f1": {"full": row["holdout_metrics"]["macro_f1"]}})
    run.write_json(parent / "run_plan.json", plan)
    run.write_json(report, {"schema": "servicerobot.diagnosis.centered_report.v1", "plan": plan, **run.SCOPE,
                            "input_hashes_unchanged": True, "completed_fits": 4, "completed_partitions": results})
    return root


@pytest.fixture(scope="module")
def fixture_parent(tmp_path_factory):
    return synthetic_parent(tmp_path_factory.mktemp("weight_parent"), False)


@pytest.fixture
def args(fixture_parent, tmp_path):
    root = shutil.copytree(fixture_parent, tmp_path / "fixture")
    return dict(data_dir=root / "data", output=tmp_path / "output", serving_dir=SERVING,
                reference_report=root / "previous/centered_report.json", data_kind="synthetic_fixture", rounds=2)


def test_native_fits_get_only_planned_rows_and_fit_weights(args, monkeypatch):
    data = run.load_dataset(args["data_dir"] / "enhanced_train.npz")
    out = args["output"]
    original = run.lgb.LGBMClassifier.fit
    calls = []

    def verify(model, frame, labels, **kwargs):
        assert set(kwargs) == {"sample_weight"}
        plan = run._read(out / "run_plan.json")
        split = plan["partitions"][len(calls) // 2]
        mode = (BASE, ADJUSTED)[len(calls) % 2]
        ids = frame.index.to_numpy()
        assert len(ids) == split["fit_rows"] and frame.shape[1] == 249
        assert set(data["groups"][ids]) == set(split["fit_assets"])
        np.testing.assert_array_equal(frame.to_numpy(), data["features"][ids])
        np.testing.assert_array_equal(labels, data["y"][ids])
        expected, audit = fit_robot_weights(labels, data["groups"][ids], split["holdout_support"]["class_order"])
        assert audit == split["fit_contributions"]
        np.testing.assert_array_equal(kwargs["sample_weight"], expected[mode])
        calls.append(mode)
        return original(model, frame, labels, **kwargs)

    monkeypatch.setattr(run.lgb.LGBMClassifier, "fit", verify)
    report = run.benchmark(**args)
    assert calls == [BASE, ADJUSTED] * 2 and report["completed_fits"] == report["plan"]["planned_fits"] == 4
    assert report == run._read(out / "weight_report.json")
    for entry in report["completed_partitions"]:
        assert entry["full_metrics_reproduced"] and entry["full_model_reproduced"]
        child = run._read(out / entry["report_file"])
        for mode, row in child["experiments"].items():
            assert row["sample_weight_sha256"] == child["split"]["weight_sha256"][mode]
            assert row["reloaded_scores_match"] and row["feature_policy"]["policy"] == "full"
            assert row["weight_policy_sha256"] == run.spec_hash(run.policy_specs()[mode])
    with pytest.raises(ValueError, match="new directory"):
        run.benchmark(**args)


def test_partition_weights_do_not_depend_on_held_row_order_or_sensor_values(args):
    paths = run._inputs(args["data_dir"], SERVING, args["reference_report"])
    hashes = run._hashes(paths)
    report = run._read(paths["reference_report"])
    plan, item = report["plan"], report["completed_partitions"][0]
    planned = plan["partitions"][0]
    names = planned["holdout_support"]["class_order"]
    data = run.load_dataset(paths["training_windows"], with_features=False)

    def prepare():
        return run._prepare_split(paths, hashes, planned, item, names, data, plan, plan["feature_policies"]["full"])

    original, (_, held, weights) = prepare()
    # Hold group membership and per-robot label counts fixed, change only held observations.
    for robot in planned["holdout_assets"]:
        rows = np.flatnonzero(data["groups"] == robot)
        data["y"][rows] = np.roll(data["y"][rows], 1)
    data["X"][held] = 9
    data["S"][held] = -9
    after, (_, same_held, other) = prepare()
    np.testing.assert_array_equal(held, same_held)
    assert original == after
    for mode in (BASE, ADJUSTED):
        np.testing.assert_array_equal(weights[mode], other[mode])


def test_uniform_fit_saves_distribution_without_duplicates(tmp_path, monkeypatch):
    parent = synthetic_parent(tmp_path, True)
    monkeypatch.setattr(run, "_fit", lambda *a: pytest.fail("duplicate fit"))
    report = run.benchmark(parent / "data", parent / "out", SERVING, parent / "previous/centered_report.json",
                           data_kind="synthetic_fixture", rounds=2)
    assert report["completed_fits"] == report["plan"]["planned_fits"] == 0
    assert all(not p["changed"] and p["fit_contributions"] for p in report["plan"]["partitions"])


@pytest.mark.parametrize("error", ["data", "parent", "params", "manifest", "partition", "metric", "weight",
                                   "feature", "labels", "indices", "recorded", "budget", "unsafe"])
def test_both_partitions_checked_before_first_fit(args, error, monkeypatch):
    monkeypatch.setattr(run, "_fit", lambda *a: pytest.fail("unexpected fit"))
    ref = args["reference_report"]
    parent = run._read(ref)
    child_file = ref.parent / "split-2026/centered_partition.json"
    if error == "data":
        file = args["data_dir"] / "enhanced_train.npz"
        file.write_bytes(file.read_bytes() + b" ")
    elif error == "manifest":
        file = child_file.parent / "full.json"
        file.write_bytes(file.read_bytes() + b" ")
    elif error == "recorded":
        args.update(data_kind="aihub_recorded", rounds=80)
    elif error == "budget":
        args["rounds"] = 81
    elif error == "unsafe":
        args["output"] = args["data_dir"] / "new"
    elif error == "parent":
        parent["official_validation_evaluated"] = True
    elif error == "params":
        parent["plan"]["parameters"]["random_state"] = 43
        (ref.parent / "run_plan.json").write_text(json.dumps(parent["plan"]))
    else:
        child = run._read(child_file)
        row = child["experiments"][0]
        if error == "metric":
            row["holdout_metrics"]["macro_f1"] = 0.0
        elif error == "feature":
            row["feature_policy"]["policy"] = "window_centered_history"
        else:
            key = {"weight": "sample_weight_sha256", "indices": "fit_index_sha256",
                   "labels": "fit_labels_sha256", "partition": "holdout_index_sha256"}[error]
            child["split"][key] = "0" * 64
        child_file.write_text(json.dumps(child))
        parent["completed_partitions"][1]["report_sha256"] = run.file_sha256(child_file)
    ref.write_text(json.dumps(parent))
    with pytest.raises(ValueError):
        run.benchmark(**args)
    assert not (args["output"] / "run_plan.json").exists()


def test_failure_preserves_first_model_and_plan(args, monkeypatch):
    fit = run._fit

    def interrupt(folder, *a):
        if folder.name == ADJUSTED:
            raise RuntimeError("synthetic interruption")
        return fit(folder, *a)

    monkeypatch.setattr(run, "_fit", interrupt)
    with pytest.raises(RuntimeError, match="interruption"):
        run.benchmark(**args)
    out = args["output"]
    assert (out / "run_plan.json").is_file() and (out / "split-100" / BASE / "full.lgb.txt").is_file()
    assert not (out / "weight_report.json").exists()
    assert json.loads((out / "training_events.jsonl").read_text().splitlines()[-1])["event"] == "run_failed"
