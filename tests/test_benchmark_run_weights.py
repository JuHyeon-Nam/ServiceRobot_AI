"""Synthetic windows only. Exercise the correction and persistence, not model quality."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import benchmark_run_weights as run
import diagnosis_run_weights as policy
from diagnosis_fit_runs import summarize_fit
from diagnosis_run_weights import BASE, ADJUSTED, fit_run_weights

NAMES = ["정상", "A"]


def times(seconds):
    return np.array([f"2026-01-01T00:{s // 60:02d}:{s % 60:02d}Z" for s in seconds])


def test_scatter_to_input_order_row_mean_normal_and_cut_boundaries():
    # Two robots, including 60s exactly, 61s, and a normal interrupting two A runs.
    y = np.array([0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1])
    g = np.array(list("aaaaaaabbbbb"))
    t = times([0, 60, 121, 122, 123, 124, 125, 0, 1, 2, 3, 4])
    order = np.array([4, 2, 10, 7, 1, 5, 9, 3, 6, 11, 8, 0])
    weights, table = fit_run_weights(y[order], g[order], t[order], NAMES)
    base = policy.class_weights(y[order], BASE)
    np.testing.assert_array_equal(weights[BASE], base)
    lengths = np.array([2, 2, 1, 2, 2, 1, 1, 1, 2, 2, 1, 1])
    expected = (1 + 1 / np.sqrt(lengths)) / 2
    for robot in ("a", "b"):
        for i, name in enumerate(NAMES):
            cell = (g == robot) & (y == i)
            expected[cell] /= expected[cell].mean()
            row = table[name]["per_robot"][robot]
            assert row["weight_before"] == pytest.approx(row["weight_after"])
            assert row["weight_after"] == pytest.approx(weights[ADJUSTED][cell[order]].sum())
    np.testing.assert_allclose(weights[ADJUSTED], base * expected[order], rtol=1e-14)
    assert table["정상"]["per_robot"]["a"]["length_counts"] == {"1": 2, "2": 1}
    assert table["A"]["top3_share_after"] < table["A"]["top3_share_before"]


def test_identical_lengths_preserve_bits_even_with_different_cells():
    weights, _ = fit_run_weights([0] * 3 + [1] * 2 + [0] * 3, ["r"] * 8, times(range(8)), NAMES)
    np.testing.assert_array_equal(weights[BASE], weights[ADJUSTED])


@pytest.mark.parametrize("y,g,t,names", [
    ([0, 1], ["r", "r"], times([0, 0]), NAMES), ([0, 1], ["x", "y"], times([0]), NAMES),
    ([0, 1], ["r", " "], times([0, 1]), NAMES), ([0, 1], [1, 2], times([0, 1]), NAMES),
    ([0, 0], ["r", "r"], times([0, 1]), NAMES), ([0, 2], ["r", "r"], times([0, 1]), NAMES),
    ([0., 1.], ["r", "r"], times([0, 1]), NAMES), ([0, 1], ["r", "r"], times([0, 1]), ["A", "A"]),
    ([0, 1], ["r", "r"], times([0, 1]), ["B", "A"]), ([0, 1], ["r", "r"], ["", "x"], NAMES),
])
def test_invalid_inputs(y, g, t, names):
    with pytest.raises(ValueError):
        fit_run_weights(y, g, t, names)


@pytest.mark.parametrize("bad", [np.nan, np.inf, 0, -1])
def test_invalid_control_rejected(monkeypatch, bad):
    monkeypatch.setattr(policy, "class_weights", lambda y, m: np.array([1., bad]))
    with pytest.raises(ValueError):
        fit_run_weights([0, 1], ["r", "r"], times([0, 1]), NAMES)


def test_denominator_must_conserve_mass(monkeypatch):
    monkeypatch.setattr(policy.np, "average", lambda x, weights: x.mean())
    with pytest.raises(ValueError, match="nonconserving"):
        fit_run_weights([0, 0, 1, 0], ["r"] * 4, times(range(4)), NAMES)


def test_only_fit_rows_contribute_and_frozen_histograms_are_checked():
    rows = dict(y=np.array([0, 0, 1, 1, 0, 1]), groups=np.array(list("aaabab")), target_times=times(range(6)))
    fit, held = np.array([0, 1, 2, 4]), np.array([3, 5])
    y, g, t = (rows[key][fit] for key in ("y", "groups", "target_times"))
    dist = {**summarize_fit(y, g, t, NAMES), "split_seed": 100}
    w, table = fit_run_weights(y, g, t, NAMES)
    for cell in table.values():
        cell["robots"] = 1
    digest = run.array_hash(w[BASE], "<f8")
    old = dict(fit_assets=["a"], holdout_assets=["b"], fit_rows=4, holdout_rows=2, fit_contributions=table,
               split_seed=100, fit_index_sha256=run.array_hash(fit), holdout_index_sha256=run.array_hash(held),
               sample_weight_sha256=digest, weight_sha256={BASE: digest}, fit_labels_sha256=run.array_hash(y),
               reference_model_sha256="model", reference_flat_metrics_sha256="metrics")
    _, info = run.audit.verify_fit(rows, old, NAMES)
    before, _ = run._prepare_split(rows, old, info, dist, NAMES)
    rows["y"][held] = 0
    rows["target_times"][held] = "invalid"
    after, _ = run._prepare_split(rows, old, info, dist, NAMES)
    assert before == after and before["changed"]
    with pytest.raises(ValueError, match="roster"):
        run._prepare_split(rows, old, {**info, "fit_robot_codes_sha256": "bad"}, dist, NAMES)
    with pytest.raises(ValueError, match="weights"):
        run._prepare_split(rows, {**old, "sample_weight_sha256": "bad"}, info, dist, NAMES)
    dist["by_robot"]["a"]["by_class"]["정상"]["length_counts"] = {"3": 1}
    with pytest.raises(ValueError, match="histograms"):
        run._prepare_split(rows, old, info, dist, NAMES)


@pytest.mark.parametrize("case", ["native", "skip", "failure", "mutate"])
def test_lifecycle(monkeypatch, tmp_path, case):
    data, out = tmp_path / "data", tmp_path / "results"
    data.mkdir()
    names = run._read(ROOT / "data/processed/robot_pdm_enhanced_meta.json")["class_names"]
    y = np.tile(np.arange(9), 48)
    y[1] = 0
    groups = np.repeat(["a", "b"], 216)
    fit, held = np.arange(216), np.arange(216, 432)
    path = data / "tiny.npz"
    rng = np.random.default_rng(0)
    np.savez(path, X=rng.normal(size=(432, 30, 7)), S=rng.normal(size=(432, 9)), y=y, groups=groups)
    weights, _ = fit_run_weights(y[fit], groups[fit], times(fit), names)
    part = dict(split_seed=100, changed=case != "skip", fit_index_sha256=run.array_hash(fit),
                fit_labels_sha256=run.array_hash(y[fit]), holdout_index_sha256=run.array_hash(held),
                weight_sha256={k: run.array_hash(w, "<f8") for k, w in weights.items()},
                reference_flat_metrics_sha256="synthetic", reference_model_sha256="synthetic")
    plan = dict(planned_fits=2 * int(part["changed"]), partitions=[part], class_order=names,
                feature_policy=run.feature_policy_spec(run._read(ROOT / "data/processed/enhanced_meta.json"), "full"),
                weight_policy_sha256={k: "synthetic" for k in weights}, parameters=run.parameters(2, "multiclass"))
    monkeypatch.setattr(run, "_inputs", lambda _: {"training_windows": path})
    monkeypatch.setattr(run, "_prepare", lambda *_: (plan, {100: (fit, held, weights)}, (y, groups)))
    if case in ("failure", "mutate"):
        if case == "failure":
            weights[ADJUSTED][0] += 1
        else:
            def mutate(*args):
                plan["planned_fits"] = 3
                return np.zeros((432, 249))
            monkeypatch.setattr(run, "make_feature_matrix_batched", mutate)
        with pytest.raises(ValueError, match="changed"):
            run.benchmark(data, out)
        assert not (out / "weight_report.json").exists()
        assert "run_failed" in (out / "training_events.jsonl").read_text()
        if case == "failure":
            assert (out / "split-100" / BASE / "full.lgb.txt").exists()
    else:
        report = run.benchmark(data, out)
        assert report["completed_fits"] == plan["planned_fits"]
        if case == "native":
            child = run._read(out / "split-100/weight_partition.json")
            assert set(child["experiments"]) == {BASE, ADJUSTED}
            assert all(row["reloaded_scores_match"] for row in child["experiments"].values())
        else:
            assert not (out / "split-100").exists()
    frozen = (out / "run_plan.json").read_bytes()
    with pytest.raises(ValueError, match="new directory"):
        run.benchmark(data, out)
    assert (out / "run_plan.json").read_bytes() == frozen
