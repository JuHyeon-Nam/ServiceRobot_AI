"""Verify saved extra-tree pairs and summarize same-window outcomes without fitting."""
import argparse
from pathlib import Path
import resource
import sys
import time

import lightgbm as lgb
import numpy as np

import diagnosis_robot_sensitivity as counts
from audit_robot_sensitivity import _check_matrix, _read
from audit_run_weight_pairs import _check, paired_counts
from benchmark_centered import array_hash, metrics_with_assets, policy_frame, robot_scores
from benchmark_diagnosis import write_json
from benchmark_extra_trees import CANDIDATE, CONTROL, MODES, SCOPE, SPLIT_SEEDS, WEIGHT, check_native, configurations
from pdm_runtime import make_feature_matrix_batched
from train_diagnosis import ROOT, file_sha256, load_dataset


def compare_predictions(actual, robots, predictions, names, rows):
    sparse, cubes = {}, {}
    for robot in np.unique(robots):
        mask = robots == robot
        values = paired_counts(actual[mask], predictions[CONTROL][mask], predictions[CANDIDATE][mask], len(names))
        cube = counts.paired_cube(values, len(names), int(mask.sum()))
        for mode, axis in ((CONTROL, 2), (CANDIDATE, 1)):
            analysis = rows[mode]["holdout_metrics"]["asset_error_analysis"]
            _check_matrix(cube.sum(axis), analysis["per_asset"][robot])
        sparse[str(robot)], cubes[str(robot)] = values, cube
    for mode, axis in ((CONTROL, 2), (CANDIDATE, 1)):
        _check_matrix(sum(cubes.values()).sum(axis), rows[mode]["holdout_metrics"])
    summary = counts.sensitivity(cubes, names)
    # The earlier helper names the two axes after its weight policies. Only the
    # axis positions and count arithmetic carry over, not those model names.
    for subset in (summary["full"], *summary["exclude_one"].values()):
        subset[CONTROL] = subset.pop(counts.BASE)
        subset[CANDIDATE] = subset.pop(counts.ADJUSTED)
    return {"by_robot": sparse, "sensitivity": summary}


def replay(folder, data, plan, part, item):
    seed, names = part["split_seed"], plan["class_order"]
    split = folder / f"split-{seed}"
    child = _read(split / "tree_partition.json", item["report_sha256"])
    rows = child["experiments"]
    held = np.flatnonzero(np.isin(data["groups"], part["holdout_assets"]))
    y, robots = data["y"][held], data["groups"][held]
    if (seed != item["split_seed"] or seed != child["split_seed"] or set(rows) != set(MODES)
            or item["report_file"] != f"split-{seed}/tree_partition.json" or not item["native_only_toggle"]
            or len(held) != part["holdout_rows"] or array_hash(held) != part["holdout_index_sha256"]
            or array_hash(y) != part["holdout_labels_sha256"] or np.unique(robots).tolist() != part["holdout_assets"]
            or np.isin(robots, part["fit_assets"]).any()
            or rows[CANDIDATE]["native_parameters"] != {**rows[CONTROL]["native_parameters"], "extra_trees": True}):
        raise ValueError("split, parameters or holdout changed")
    features = make_feature_matrix_batched(data["X"][held], data["S"][held])
    frame = policy_frame(features, np.arange(len(held)), plan["feature_policy"])
    del features
    predictions = {}
    for mode in MODES:
        row, sub = rows[mode], split / mode
        manifest = _read(sub / "full.json", row["manifest_sha256"])
        if (any(row[k] != v for k, v in manifest.items()) or row["parameters"] != plan["parameters"][mode]
                or row["class_order"] != names or row["feature_policy"] != plan["feature_policy"]
                or row["actual_iterations"] != plan["rounds"] or not row["reloaded_scores_match"]
                or any(row[k] != part[k] for k in ("fit_index_sha256", "fit_labels_sha256", "sample_weight_sha256"))):
            raise ValueError("unexpected manifest or training policy")
        path = sub / "full.lgb.txt"
        _check(path, row["model_sha256"])
        model = lgb.Booster(model_file=str(path))
        check_native(model.params, mode, plan["rounds"], len(names))
        if model.params != row["native_parameters"] or model.current_iteration() != plan["rounds"]:
            raise ValueError("native settings differ")
        scores = model.predict(frame, num_threads=2)
        metrics = metrics_with_assets(y, scores, robots, names)
        if metrics != row["holdout_metrics"] or robot_scores(metrics) != row["per_robot_class_metrics"]:
            raise ValueError("replayed robot or overall scores differ")
        predictions[mode] = scores.argmax(axis=1)
    return {"split_seed": seed, "holdout_index_sha256": array_hash(held), "both_metrics_reproduced": True,
            **compare_predictions(y, robots, predictions, names, rows)}


def audit(npz: Path, folder: Path):
    start = time.perf_counter()
    target = folder / "paired_counts.json"
    if any(p.is_symlink() for p in (folder, *folder.parents)) or target.exists() or target.is_symlink():
        raise ValueError("expected fresh paired output")
    path = folder / "tree_report.json"
    digest = file_sha256(path)
    report = _read(path, digest)
    plan = _read(folder / "run_plan.json", report["plan_sha256"])
    if (report["schema"] != "servicerobot.diagnosis.extra_trees_report.v1"
            or plan["schema"] != "servicerobot.diagnosis.extra_trees_plan.v1"
            or report["completed_fits"] != 4 or not report["input_hashes_unchanged"]
            or any(report[k] != v or plan[k] != v for k, v in SCOPE.items())
            or plan["parameters"] != configurations(80) or plan["rounds"] != 80
            or plan["feature_policy"]["policy"] != "full" or plan["weight_mode"] != WEIGHT
            or [p["split_seed"] for p in plan["partitions"]] != list(SPLIT_SEEDS)):
        raise ValueError("expected a complete fixed extra_trees comparison")
    for name, expected in plan["lineage_sha256"].items():
        if name.endswith(".py"):
            _check(ROOT / "src" / name, expected)
    _check(npz, plan["lineage_sha256"]["training_windows"])
    data = load_dataset(npz, with_features=False)
    results = []
    for part, item in zip(plan["partitions"], report["completed_partitions"], strict=True):
        pair = replay(folder, data, plan, part, item)
        results.append(pair)
        print(f"split={part['split_seed']} replay=verified changed={pair['sensitivity']['full']['transitions']['changed']}")
    _check(path, digest)
    _check(folder / "run_plan.json", report["plan_sha256"])
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write_json(target, {"schema": "servicerobot.diagnosis.extra_tree_pairs.v1", **SCOPE,
                        "report_sha256": digest, "script_sha256": file_sha256(Path(__file__)),
                        "class_order": plan["class_order"], "columns": ["actual", *MODES, "windows"],
                        "delta": "candidate_minus_control_before_rounding", "macro_f1": "fixed_nine_zero_division_0",
                        "partitions": results,
                        "resources": {"elapsed_seconds": round(time.perf_counter() - start, 4),
                                      "platform": sys.platform,
                                      "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    audit(**vars(parser.parse_args()))
