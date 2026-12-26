"""Synthetic replay and output-integrity guards for the score audit."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_score_ranks as audit
from audit_run_weight_pairs import paired_counts
from test_benchmark_leaf_budget import synthetic_pair


@pytest.mark.parametrize("change", [None, "native", "tree", "metrics", "robot", "predictions", "input", "plan"])
def test_replay_requires_complete_agreement(tmp_path, monkeypatch, change):
    plan, paths, data, indices = training = synthetic_pair(tmp_path)
    original = data.copy()
    folder, output = tmp_path / "models", tmp_path / "score"
    monkeypatch.setattr(audit.train, "_prepare", lambda _: training)
    report = audit.train.benchmark(tmp_path / "data", folder)
    item = report["completed_partitions"][0]
    rows = audit._read(folder / item["report_file"], item["report_sha256"])["experiments"]
    held = indices[100][1]
    y, robots = data["y"][held], data["groups"][held]
    features = audit.make_feature_matrix_batched(original["X"][held], original["S"][held])
    sizes, predictions = {}, []
    for mode in audit.MODES:
        key = f"split-100/{mode}/full.lgb.txt"
        paths[key] = folder / key
        booster = audit.lgb.Booster(model_file=str(paths[key]))
        sizes[mode] = audit.leaf.tree_sizes(booster, mode, 18)
        predictions.append(booster.predict(features, num_threads=2).argmax(axis=1))
    recorded = {}
    for robot in np.unique(robots):
        mask = robots == robot
        recorded[robot] = paired_counts(y[mask], *(p[mask] for p in predictions), 9)
    pair = {"tree_sizes": sizes, "by_robot": recorded}
    plan["lineage_sha256"] = audit._hashes(paths)
    monkeypatch.setattr(audit, "_prepare", lambda *_: (plan, paths, original, {100: (held, rows, pair)}))
    row = rows["leaves31"]
    if change == "native":
        row["native_parameters"]["num_leaves"] = 63
    elif change == "tree":
        sizes["control"]["trees"] = 0
    elif change == "metrics":
        row["holdout_metrics"]["accuracy"] = -1
    elif change == "robot":
        row["per_robot_class_metrics"].clear()
    elif change == "predictions":
        next(iter(recorded.values()))[0][3] += 1
    elif change == "input":
        plan["lineage_sha256"]["split-100/leaves31/full.lgb.txt"] = "wrong"
    elif change == "plan":
        original_partition = audit._partition

        def modify(*args):
            result = original_partition(*args)
            plan["rounds"] += 1
            return result

        monkeypatch.setattr(audit, "_partition", modify)

    if change:
        with pytest.raises(ValueError):
            audit.audit(tmp_path / "input", folder, output)
        assert not (output / "score_ranks_report.json").exists()
        assert not (output / "split-100.json").exists()
        assert json.loads((output / "training_events.jsonl").read_text().splitlines()[-1])["event"] == "audit_failed"
        return
    result = audit.audit(tmp_path / "input", folder, output)
    child = result["completed_partitions"][0]
    assert child["stable_sort_verified"] and child["metrics_and_pairs_reproduced"]
    assert not result["model_trained"] and not result["official_validation_read"]
    saved = audit._read(output / child["report_file"], child["report_sha256"])
    assert saved["plan_sha256"] == audit.file_sha256(output / "run_plan.json")
    assert sum(state["windows"] for state in saved["transitions"].values()) == len(held)
    assert all([c["axes"] for c in saved["by_robot"][r]] == recorded[r] for r in recorded)
    with pytest.raises(ValueError, match="new directory"):
        audit.audit(tmp_path / "input", folder, output)


@pytest.mark.parametrize("source", ["data", "models"])
def test_no_nested_results(tmp_path, source):
    with pytest.raises(ValueError, match="separate"):
        audit.audit(tmp_path / "data", tmp_path / "models", tmp_path / source / "results")


def test_reject_symlinked_models_before_preparation(tmp_path):
    models = tmp_path / "models"
    models.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    with pytest.raises(ValueError, match="regular model"):
        audit.audit(tmp_path / "data", models, tmp_path / "output")
    assert not (tmp_path / "output").exists()
