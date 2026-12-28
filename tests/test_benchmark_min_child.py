"""Synthetic tests only; these fits carry no robot performance evidence."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_min_child as run
from test_benchmark_leaf_budget import synthetic_pair


def tiny_child(tmp_path):
    plan, paths, data, ids = synthetic_pair(tmp_path)
    plan.update(schema=run.PLAN, parameters=run.configurations(2), modes=list(run.MODES),
                fit_batch_rows=97, replay_threads=2)
    return plan, paths, data, ids


def test_fixed_child_minimum():
    base, candidate = run.configurations(80).values()
    assert base["min_child_samples"] == 40 and candidate == {**base, "min_child_samples": 160}
    assert base["num_leaves"] == 63 and base["max_depth"] == 8 and base["random_state"] == 42
    assert base["n_estimators"] == 80 and base["n_jobs"] == 2


@pytest.mark.parametrize("key", ["min_data_in_leaf", "num_leaves", "max_depth", "boosting", "extra_trees",
                                  "seed", "num_threads", "num_iterations", "objective", "num_class"])
def test_native_budget(key):
    p = dict(min_data_in_leaf=160, num_leaves=63, max_depth=8, boosting="gbdt", extra_trees=False, seed=42,
             num_threads=2, num_iterations=80, objective="multiclass", num_class=9)
    run.check_native(p, run.CANDIDATE, 80, 9)
    with pytest.raises(ValueError, match="native"):
        run.check_native(p, run.CONTROL, 80, 9)
    p[key] = 1
    with pytest.raises(ValueError, match="native"):
        run.check_native(p, run.CANDIDATE, 80, 9)


@pytest.mark.parametrize("case", ["ok", "config", "weights", "holdout", "model", "metrics", "budget", "input"])
def test_require_frozen_plan_and_control(tmp_path, monkeypatch, case):
    plan, paths, data, ids = inputs = tiny_child(tmp_path)
    monkeypatch.setattr(run, "_prepare", lambda _: inputs)
    out = tmp_path / "results"
    if case == "config":
        plan["parameters"][run.CANDIDATE]["num_leaves"] = 31
    elif case == "weights":
        ids[100][2][0] += 1
    elif case == "holdout":
        ids[100][1][0] += 1
    elif case == "model":
        plan["partitions"][0]["reference_model_sha256"] = "wrong"
    elif case == "metrics":
        plan["partitions"][0]["reference_flat_metrics_sha256"] = "wrong"
    elif case == "budget":
        plan["planned_fits"] += 2
    elif case == "input":
        paths["extra"] = tmp_path / "reference/full.json"
    if case != "ok":
        with pytest.raises(ValueError):
            run.benchmark(tmp_path / "data", out)
        assert not (out / "split-100/child160").exists() and not (out / "child_report.json").exists()
        if case != "budget":
            assert json.loads((out / "training_events.jsonl").read_text().splitlines()[-1])["event"] == "run_failed"
        return
    report = run.benchmark(tmp_path / "data", out)
    assert report["input_hashes_unchanged"] and report["completed_fits"] == 2
    child = report["completed_partitions"][0]
    rows = run._read(out / child["report_file"], child["report_sha256"])["experiments"]
    base, candidate = [rows[mode] for mode in run.MODES]
    assert candidate["native_parameters"] == {**base["native_parameters"], "min_data_in_leaf": 160}
    assert base["model_sha256"] == plan["partitions"][0]["reference_model_sha256"]
    assert child["control_metrics_reproduced"] and all(r["reloaded_scores_match"] for r in rows.values())
    assert base["sample_weight_sha256"] == candidate["sample_weight_sha256"]
    with pytest.raises(ValueError, match="new directory"):
        run.benchmark(tmp_path / "data", out)
