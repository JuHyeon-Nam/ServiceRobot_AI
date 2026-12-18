"""Replay the two fixed run-weight pairs. Retain counts, never per-window predictions."""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np

from benchmark_centered import _read, array_hash, metrics_with_assets, policy_frame
from benchmark_diagnosis import write_json
from benchmark_run_weights import ADJUSTED, BASE, SCOPE, SPLIT_SEEDS
from pdm_runtime import make_feature_matrix_batched
from train_diagnosis import file_sha256, load_dataset


def paired_counts(actual, control, candidate, classes):
    """Sparse [actual, control prediction, candidate prediction, windows] in class-index order."""
    vectors = [np.asarray(v) for v in (actual, control, candidate)]
    if (type(classes) is not int or classes < 2 or not vectors[0].size
            or any(v.ndim != 1 or v.shape != vectors[0].shape or v.dtype.kind not in "iu"
                   or v.min() < 0 or v.max() >= classes for v in vectors)):
        raise ValueError("expected aligned in-range class indices")
    counts = np.zeros((classes, classes, classes), dtype=np.int64)
    np.add.at(counts, tuple(vectors), 1)
    return [[int(i), int(j), int(k), int(counts[i, j, k])] for i, j, k in np.argwhere(counts)]


def _check(path, digest):
    if path.is_symlink() or not path.is_file() or file_sha256(path) != digest:
        raise ValueError(f"unexpected input: {path.name}")


def replay(folder, plan, part, item, data):
    seed, names = part["split_seed"], plan["class_order"]
    split = folder / f"split-{seed}"
    path = split / "weight_partition.json"
    _check(path, item["report_sha256"])
    report = _read(path)
    held = np.flatnonzero(np.isin(data["groups"], part["holdout_assets"]))
    if (split.is_symlink() or report["split_seed"] != seed or item["split_seed"] != seed
            or array_hash(held) != part["holdout_index_sha256"] or len(held) != part["holdout_rows"]):
        raise ValueError("unexpected partition or holdout order")
    y, robots = data["y"][held], data["groups"][held]
    features = make_feature_matrix_batched(data["X"][held], data["S"][held])
    frame = policy_frame(features, np.arange(len(held)), plan["feature_policy"])
    predictions = []
    for mode in (BASE, ADJUSTED):
        row = report["experiments"][mode]
        model = split / mode / "full.lgb.txt"
        if (model.parent.is_symlink() or row["class_order"] != names or not row["reloaded_scores_match"]
                or row["feature_policy"] != plan["feature_policy"]
                or row["sample_weight_sha256"] != part["weight_sha256"][mode]):
            raise ValueError("unexpected model or policy")
        _check(model, row["model_sha256"])
        scores = lgb.Booster(model_file=str(model)).predict(frame, num_threads=2)
        if metrics_with_assets(y, scores, robots, names) != row["holdout_metrics"]:
            raise ValueError("replayed holdout metrics differ")
        predictions.append(scores.argmax(axis=1))
    control, candidate = predictions
    counts = {}
    for robot in part["holdout_assets"]:
        mask = robots == robot
        counts[robot] = paired_counts(y[mask], control[mask], candidate[mask], len(names))
    return {"split_seed": seed, "holdout_index_sha256": array_hash(held),
            "both_metrics_reproduced": True, "by_robot": counts}


def audit(npz: Path, folder: Path):
    target = folder / "paired_counts.json"
    if folder.is_symlink() or target.exists() or target.is_symlink():
        raise ValueError("expected a new paired result in a regular experiment folder")
    path = folder / "weight_report.json"
    bound = file_sha256(path)
    report = _read(path)
    _check(folder / "run_plan.json", report["plan_sha256"])
    plan = _read(folder / "run_plan.json")
    if (report["schema"] != "servicerobot.diagnosis.run_weights_report.v1"
            or report["completed_fits"] != 4 or not report["input_hashes_unchanged"]
            or any(report[k] != v or plan[k] != v for k, v in SCOPE.items())
            or [p["split_seed"] for p in plan["partitions"]] != list(SPLIT_SEEDS)
            or plan["feature_policy"]["policy"] != "full" or len(plan["class_order"]) != 9):
        raise ValueError("expected the complete diagnostic comparison")
    _check(npz, plan["lineage_sha256"]["training_windows"])
    data = load_dataset(npz, with_features=False)
    results = [replay(folder, plan, part, item, data)
               for part, item in zip(plan["partitions"], report["completed_partitions"], strict=True)]
    _check(path, bound)
    write_json(target, {"schema": "servicerobot.diagnosis.run_weight_pairs.v1", **SCOPE,
                        "script_sha256": file_sha256(Path(__file__)), "report_sha256": bound,
                        "class_order": plan["class_order"], "columns": ["actual", BASE, ADJUSTED, "windows"],
                        "partitions": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    audit(**vars(parser.parse_args()))
