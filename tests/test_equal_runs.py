"""Synthetic weighting, alignment and LightGBM contracts, not performance results."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import benchmark_equal_runs as run
from benchmark_centered import array_hash, spec_hash
from diagnosis_equal_runs import CANDIDATE, CONTROL, MODES, POLICY, equal_run_weights
from diagnosis_evaluation import class_weights


def tiny():
    # Within robot a: three normal, one fault, one normal, then two normal after a gap.
    y = np.array([0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1])
    g = np.array(list("aaaaaaabbbb"))
    dates = ["00:00", "00:01", "01:01", "01:02", "01:03", "02:04", "02:05", "00:00", "00:01", "02:00", "02:01"]
    t = np.array(["2026-01-01T00:" + v + "Z" for v in dates])
    return y, g, t, ["정상", "fault"], class_weights(y, "sqrt_balanced"), np.arange(len(y))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_actual_row_multipliers_for_shuffled_input(seed):
    y, g, times, names, base, fit = tiny()
    perm = np.random.default_rng(seed).permutation(len(y))
    adjusted, table = equal_run_weights(y[perm], g[perm], times[perm], names, base[perm], fit)
    expected = np.array([2/3, 2/3, 2/3, 1, 2, 1, 1, 1, 1, 1, 1])
    np.testing.assert_allclose(adjusted, (expected * base)[perm])
    for name, robot, lengths in [("정상", "a", [3, 1, 2]), ("fault", "a", [1]), ("fault", "b", [2, 2])]:
        cell = table["by_class"][name]["per_robot"][robot]
        assert cell[CONTROL]["total"] == pytest.approx(cell[CANDIDATE]["total"])
        assert cell[CANDIDATE]["singleton_share"] == pytest.approx(lengths.count(1) / len(lengths))
        assert cell[CANDIDATE]["max_window_share"] == pytest.approx(1 / (len(lengths) * min(lengths)))
    assert table["fit_cells"] == 3 and table["fit_runs"] == 6
    assert table["overall"]["singleton_runs"] == 2
    assert table["lengths_sha256"] == spec_hash([["a", "fault", [1]], ["a", "정상", [3, 1, 2]],
                                                ["b", "fault", [2, 2]]])


def test_no_clipping_short_run_and_no_merging_across_other_labels():
    y = np.array([0] * 24 + [1, 0])
    times = np.array([f"2026-01-01T00:00:{i:02}Z" for i in range(len(y))])
    base = class_weights(y, "sqrt_balanced")
    result, _ = equal_run_weights(y, np.repeat("a", len(y)), times, ["정상", "fault"], base, np.arange(len(y)))
    assert result[-1] / base[-1] == pytest.approx(12.5)
    assert result[:24].sum() == pytest.approx(result[-1])


@pytest.mark.parametrize("case", ["order", "baseline", "nan", "duplicates", "names", "incomplete"])
def test_bad_inputs(case):
    y, g, times, names, base, fit = tiny()
    if case == "order":
        fit = fit[::-1]
    elif case == "baseline":
        base[1] *= 2
    elif case == "nan":
        base[2] = np.nan
    elif case == "duplicates":
        times[1] = times[0]
    elif case == "names":
        names[1] = names[0]
    else:
        names.append("missing")
    with pytest.raises(ValueError):
        equal_run_weights(y, g, times, names, base, fit)


@pytest.mark.parametrize("case", ["base", "labels", "robot", "layout", "ordered", "cells", "histogram"])
def test_drift_in_reference(case):
    y, g, times, names, base, fit = tiny()
    _, audit = equal_run_weights(y, g, times, names, base, fit)
    part = {"fit_robot_codes_sha256": "robots", "fit_labels_sha256": array_hash(y),
            "sample_weight_sha256": array_hash(base, "<f8")}
    frozen = {**audit, **part}
    key = dict(base="sample_weight_sha256", labels="fit_labels_sha256", robot="fit_robot_codes_sha256",
               layout="lengths_sha256", ordered="ordered_index_sha256", cells="fit_cells")
    if case == "histogram":
        audit["by_class"]["정상"]["per_robot"]["a"]["length_counts"] = {"6": 1}
    else:
        frozen[key[case]] = "changed"
    with pytest.raises(ValueError):
        run._weight_partition({"y": y, "groups": g}, times, names, part, (fit, [], base), frozen,
                              {"fit_contributions": audit["by_class"]})


def fixture(tmp_path):
    rng = np.random.default_rng(17)
    names = json.loads((run.reference.source.SERVING / "robot_pdm_enhanced_meta.json").read_bytes())["class_names"]
    spec = run.reference.feature_policy_spec(
        json.loads((run.reference.source.SERVING / "enhanced_meta.json").read_bytes()), "full")
    y = np.tile(np.arange(9), 96)
    y[1:6] = 0
    data = dict(y=y, groups=np.repeat(["a", "b", "c"], [648, 108, 108]), X=rng.normal(size=(864, 30, 7)).astype("f4"),
                S=rng.normal(size=(864, 9)).astype("f4"))
    fit, held = np.arange(648), np.arange(648, 864)
    times = np.array([f"2026-01-01T00:{i//60:02}:{i%60:02}Z" for i in fit])
    base = class_weights(y[fit], "sqrt_balanced")
    candidate, audit = equal_run_weights(y[fit], data["groups"][fit], times, names, base, fit)
    weights = {CONTROL: base, CANDIDATE: candidate}
    params = run.reference.configurations(2)[CONTROL]
    part = dict(split_seed=100, fit_index_sha256=array_hash(fit), fit_labels_sha256=array_hash(y[fit]),
                holdout_index_sha256=array_hash(held), holdout_labels_sha256=array_hash(y[held]),
                holdout_rows=len(held), holdout_assets=["b", "c"], fit_assets=["a"],
                weight_sha256={m: array_hash(weights[m], "<f8") for m in MODES}, weight_audit=audit,
                sample_weight_sha256=array_hash(base, "<f8"))
    folder = tmp_path / "synthetic"
    folder.mkdir()
    features = run.make_feature_matrix_batched(data["X"], data["S"])
    row = run._fit(folder, features, data, names, part, (fit, held, base), spec, params)
    part.update(reference_model_sha256=row["model_sha256"], reference_flat_metrics_sha256=spec_hash(row["holdout_metrics"]))
    plan = dict(planned_fits=2, parameters=params, rounds=2, partitions=[part], class_order=names, feature_policy=spec,
                candidate_policy=POLICY, lineage_sha256={}, data_kind="synthetic_fixture")
    return plan, {}, data, {100: (fit, held, weights)}


@pytest.mark.parametrize("case", ["success", "weights", "params", "control", "holdout", "interrupt"])
def test_synthetic_benchmark(tmp_path, monkeypatch, case):
    args = fixture(tmp_path)
    plan, _, _, indices = args
    monkeypatch.setattr(run, "_prepare", lambda _: args)
    out = tmp_path / "output"
    if case == "weights":
        indices[100][2][CANDIDATE][0] += 1
    elif case == "params":
        plan["parameters"]["extra_trees"] = True
    elif case == "holdout":
        indices[100][1][0] += 1
    elif case == "control":
        plan["partitions"][0]["reference_model_sha256"] = "changed"
    elif case == "interrupt":
        original = run._fit

        def interrupt(folder, *args):
            if folder.name == CANDIDATE:
                raise ValueError("second fit interrupted")
            return original(folder, *args)
        monkeypatch.setattr(run, "_fit", interrupt)
    if case == "success":
        report = run.benchmark(tmp_path / "data", out)
        assert report["completed_fits"] == 2 and report["input_hashes_unchanged"]
        rows = json.loads((out / "split-100/weight_partition.json").read_bytes())["experiments"]
        assert rows[CONTROL]["native_parameters"] == rows[CANDIDATE]["native_parameters"]
        assert rows[CONTROL]["sample_weight_sha256"] != rows[CANDIDATE]["sample_weight_sha256"]
        assert all(rows[m]["reloaded_scores_match"] for m in MODES)
    else:
        with pytest.raises(ValueError):
            run.benchmark(tmp_path / "data", out)
        assert not (out / "weight_report.json").exists()
        assert "run_failed" in (out / "training_events.jsonl").read_text()
        assert not (out / "split-100/equal_runs/full.lgb.txt").exists()
        if case in ("control", "interrupt"):
            assert (out / "split-100/control/full.lgb.txt").is_file()
    assert (out / "run_plan.json").is_file()
    with pytest.raises(ValueError, match="new directory"):
        run.benchmark(tmp_path / "data", out)


def test_misses_resolved_to_wrong_type_are_not_type_hits():
    from audit_equal_run_pairs import fault_outcomes

    cube = np.zeros((4, 4, 4), dtype=int)
    cube[0, 0, 1] = 20
    cube[1, 0, 1], cube[1, 0, 2], cube[1, 0, 0] = 4, 5, 2
    cube[1, 2, 0], cube[1, 1, 0], cube[1, 1, 2] = 1, 2, 3
    cube[2, 2, 2] = 7
    result = fault_outcomes(cube, ["정상", "a", "b", "missing"])
    row = result["by_actual"]["a"]
    assert (row["support"], row["resolved_to_correct"], row["resolved_to_wrong"], row["new_misses"]) == (17, 4, 5, 3)
    assert row[CONTROL] == dict(miss=11, correct=5, wrong_type=1, wrong_type_rate=1/17)
    assert row[CANDIDATE] == dict(miss=5, correct=4, wrong_type=8, wrong_type_rate=8/17)
    assert result["by_actual"]["missing"][CANDIDATE]["wrong_type_rate"] is None
    assert result["all_faults"][CANDIDATE]["wrong_type_rate"] == 8 / 24


@pytest.mark.parametrize("case", ["verified", "model", "manifest", "weights", "held", "metrics", "native", "index"])
def test_synthetic_replay(tmp_path, monkeypatch, case):
    from audit_equal_run_pairs import replay

    args = fixture(tmp_path)
    monkeypatch.setattr(run, "_prepare", lambda _: args)
    plan, _, data, _ = args
    part = plan["partitions"][0]
    folder = tmp_path / "fit"
    raw = {k: v.copy() for k, v in data.items()}
    item = run.benchmark(tmp_path / "data", folder)["completed_partitions"][0]
    path = folder / item["report_file"]
    if case in ("model", "manifest"):
        f = path.parent / CANDIDATE / ("full.lgb.txt" if case == "model" else "full.json")
        f.write_bytes(f.read_bytes() + b" ")
    if case == "weights":
        part["weight_sha256"][CANDIDATE] = "altered"
    if case == "held":
        raw["y"][-1] = 0
    if case == "index":
        part["holdout_index_sha256"] = "altered"
    if case in ("native", "metrics"):
        child = json.loads(path.read_bytes())
        row = child["experiments"][CANDIDATE]
        if case == "native":
            row["native_parameters"]["seed"] = 13
        else:
            row["holdout_metrics"]["macro_f1"] = 0.75
        path.write_text(json.dumps(child))
        item["report_sha256"] = run.file_sha256(path)
    if case != "verified":
        with pytest.raises(ValueError):
            replay(folder, raw, plan, part, item)
        return
    result = replay(folder, raw, plan, part, item)
    assert result["both_metrics_reproduced"] and set(result["by_robot"]) == {"b", "c"}
    full = result["sensitivity"]["full"]
    for mode in MODES:
        assert result["fault_outcomes"]["all_faults"][mode]["wrong_type_rate"] == full[mode]["wrong_fault_type_rate"]
    assert set(result["sensitivity"]["exclude_one"]) == {"b", "c"}
    assert full["rows"] == 216


def test_replay_does_not_replace_output(tmp_path):
    from audit_equal_run_pairs import audit

    path = tmp_path / "paired_counts.json"
    path.write_bytes(b"prior")
    with pytest.raises(ValueError, match="fresh"):
        audit(tmp_path / "unused", tmp_path)
    assert path.read_bytes() == b"prior"
