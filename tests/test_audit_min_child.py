"""Synthetic replay and fail-closed checks, not robot performance results."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_min_child as audit
from test_benchmark_min_child import tiny_child


@pytest.mark.parametrize("change", [None, "weights", "manifest", "partition", "seed", "times", "score",
                                    "labels", "fit_rows", "rank", "fit_counts", "held_counts", "runs", "trees"])
def test_separate_fit_and_held_replay(tmp_path, monkeypatch, change):
    plan, paths, data, indices = inputs = tiny_child(tmp_path)
    part, names = plan["partitions"][0], plan["class_order"]
    fit, held, _ = indices[100]
    assets, codes = np.unique(data["groups"][fit], return_inverse=True)
    counts = np.zeros((len(names), len(assets)), dtype=np.int64)
    np.add.at(counts, (data["y"][fit], codes), 1)
    part.update(fit_assets_sha256=audit.fit.spec_hash(assets.tolist()),
                fit_counts_sha256=audit.fit.array_hash(counts), fit_robot_codes_sha256=audit.fit.array_hash(codes))
    monkeypatch.setattr(audit.train, "_prepare", lambda _: inputs)
    original = data.copy()
    folder = tmp_path / "experiment"
    item = audit.train.benchmark(tmp_path / "data", folder)["completed_partitions"][0]
    y, robots = original["y"][held], original["groups"][held]
    model = audit.lgb.Booster(model_file=str(tmp_path / "reference/full.lgb.txt"))
    pred = model.predict(audit.make_feature_matrix_batched(original["X"][held], original["S"][held]),
                         num_threads=2).argmax(axis=1)
    times = np.array([f"2026-01-01T00:{i // 60:02}:{i % 60:02}Z" for i in range(len(data["y"]))])
    runs = audit.prior.summarize(y, robots, times[held], {k: pred for k in audit.prior.MODES}, names)
    by_robot = {r: [[int(a), int(p), int(p), 1] for a, p in zip(y[robots == r], pred[robots == r])]
                for r in part["holdout_assets"]}
    prior = {"runs": runs, "split_seed": 100, "holdout_index_sha256": part["holdout_index_sha256"],
             "tree_sizes": {"control": audit.leaf.tree_sizes(model, "control", 2 * len(names))},
             "by_robot": by_robot}
    # One batch and identical prior models; replay uses the new pair in 97-row batches.
    reference = audit.fit._partition({**plan, "batch_rows": len(fit), "prediction_threads": 2}, part, original,
                                     (fit, codes, counts, dict.fromkeys(audit.fit.MODES, model)))
    reference["split_seed"] = 100
    if change in ("weights", "manifest", "partition"):
        path = folder / "split-100" / {"weights": "child160/full.lgb.txt", "manifest": "control/full.json",
                                       "partition": "child_partition.json"}[change]
        path.write_bytes(path.read_bytes() + b" ")
    elif change == "seed":
        item["split_seed"] = 2026
    elif change == "times":
        times[held[0]] = times[held[1]]
    elif change == "score":
        item["macro_f1"]["child160"] = -1
    elif change == "labels":
        original["y"][held[0]] += 1
    elif change == "fit_rows":
        original["y"][fit[0]] = 0
    elif change == "rank":
        reference["by_class"][names[0]]["control"]["sole"][0] += 1
    elif change == "fit_counts":
        reference["by_robot"][assets[0]]["paired_counts"][0][-1] += 1
    elif change == "held_counts":
        prior["by_robot"][robots[0]][0][-1] += 1
    elif change == "runs":
        runs["overall"].clear()
    elif change == "trees":
        prior["tree_sizes"]["control"]["trees"] += 1
    args = (folder, plan, part, item, original, times, prior, reference)
    if change:
        with pytest.raises(ValueError):
            audit.replay(*args)
        return
    pair = audit.replay(*args)
    assert pair["both_metrics_reproduced"] and pair["control_fit_reproduced"] and pair["control_runs_reproduced"]
    assert pair["fit"]["windows"] == len(fit)
    assert set(pair["fit"]["by_robot"]).isdisjoint(pair["by_robot"])
    assert set(pair["fit"]["confusion_matrix"]) == set(audit.MODES)
    assert sum(cell[-1] for cells in pair["by_robot"].values() for cell in cells) == len(held)
    assert "leaves31" not in json.dumps(pair)
