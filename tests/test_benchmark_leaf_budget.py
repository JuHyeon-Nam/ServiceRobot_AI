"""Synthetic fixtures exercise the fixed leaf comparison, not AI-Hub performance."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_leaf_budget as run
from test_benchmark_extra_trees import tiny_plan


def synthetic_pair(tmp_path):
    plan, paths, data, indices = tiny_plan()
    plan.update(schema=run.PLAN, parameters=run.configurations(2), modes=list(run.MODES))
    part = plan["partitions"][0]
    source = tmp_path / "reference"
    source.mkdir()
    features = run.make_feature_matrix_batched(data["X"], data["S"])
    row = run._fit(source, features, data, plan["class_order"], part, indices[100],
                   plan["feature_policy"], plan["parameters"][run.CONTROL])
    part.update(reference_model_sha256=row["model_sha256"],
                reference_flat_metrics_sha256=run.spec_hash(row["holdout_metrics"]))
    return plan, paths, data, indices


def test_only_leaf_limit_changes():
    base, reduced = run.configurations(80).values()
    assert base["num_leaves"] == 63 and reduced == {**base, "num_leaves": 31}
    assert base["max_depth"] == 8 and base["random_state"] == 42
    assert base["n_jobs"] == 2 and base["n_estimators"] == 80


@pytest.mark.parametrize("key", ["num_leaves", "max_depth", "boosting", "extra_trees", "seed",
                                  "num_threads", "num_iterations", "objective", "num_class"])
def test_native_budget(key):
    params = dict(num_leaves=31, max_depth=8, boosting="gbdt", extra_trees=False, seed=42, num_threads=2,
                  num_iterations=80, objective="multiclass", num_class=9)
    run.check_native(params, run.CANDIDATE, 80, 9)
    params[key] = 1
    with pytest.raises(ValueError, match="native"):
        run.check_native(params, run.CANDIDATE, 80, 9)


@pytest.mark.parametrize("change", ["none", "reference_model", "reference_flat_metrics", "config",
                                    "holdout", "weights", "input", "budget"])
def test_comparison_must_reproduce_control(tmp_path, monkeypatch, change):
    plan, paths, data, indices = synthetic_pair(tmp_path)
    out = tmp_path / "experiment"
    monkeypatch.setattr(run, "_prepare", lambda _: (plan, paths, data, indices))
    if change.startswith("reference_"):
        plan["partitions"][0][change + "_sha256"] = "stale"
    elif change == "config":
        plan["parameters"][run.CANDIDATE]["reg_alpha"] = 2
    elif change == "holdout":
        indices[100][1][0] += 1
    elif change == "weights":
        indices[100][2][0] += 1
    elif change == "input":
        paths["new"] = tmp_path / "reference/full.json"
    elif change == "budget":
        plan["planned_fits"] = 4
    if change != "none":
        with pytest.raises(ValueError):
            run.benchmark(tmp_path / "data", out)
        assert not (out / "leaf_report.json").exists()
        if change != "budget":
            assert not (out / "split-100/leaves31").exists()
        assert json.loads((out / "training_events.jsonl").read_text().splitlines()[-1])["event"] == "run_failed"
        return
    report = run.benchmark(tmp_path / "data", out)
    assert report["completed_fits"] == 2 and report["input_hashes_unchanged"]
    item = report["completed_partitions"][0]
    assert item["control_model_reproduced"] and item["control_metrics_reproduced"]
    rows = run._read(out / item["report_file"], item["report_sha256"])["experiments"]
    base, reduced = (rows[mode] for mode in run.MODES)
    assert reduced["native_parameters"] == {**base["native_parameters"], "num_leaves": 31}
    assert base["sample_weight_sha256"] == reduced["sample_weight_sha256"]
    assert all(row["reloaded_scores_match"] and row["actual_iterations"] == 2 for row in rows.values())
    with pytest.raises(ValueError, match="new directory"):
        run.benchmark(tmp_path / "data", out)
