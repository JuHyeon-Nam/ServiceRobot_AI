"""Replay both equal-run experiment arms; distinguish detection from correct diagnosis."""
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
from benchmark_equal_runs import RUN_HASH, SCOPE, TREE_HASH, reference
from diagnosis_equal_runs import CANDIDATE, CONTROL, MODES, POLICY
from pdm_runtime import make_feature_matrix_batched
from train_diagnosis import ROOT, file_sha256, load_dataset


def fault_outcomes(cube, names):
    """Denominators are all actual fault windows of the given type, including misses."""
    normal = names.index("정상")
    rows = {}
    for i, name in enumerate(names):
        if i == normal:
            continue
        plane = cube[i]
        resolved = int(plane[normal].sum() - plane[normal, normal])
        correct = int(plane[normal, i])
        row = {"support": int(plane.sum()), "resolved_to_correct": correct,
               "resolved_to_wrong": resolved - correct,
               "new_misses": int(plane[:, normal].sum() - plane[normal, normal])}
        for mode, axis in zip(MODES, (1, 0), strict=True):
            marginal = plane.sum(axis).tolist()
            row[mode] = {"miss": marginal[normal], "correct": marginal[i],
                         "wrong_type": row["support"] - marginal[normal] - marginal[i]}
        rows[name] = row
    total = {k: sum(r[k] for r in rows.values()) for k in ("support", "resolved_to_correct",
                                                            "resolved_to_wrong", "new_misses")}
    for mode in MODES:
        total[mode] = {k: sum(r[mode][k] for r in rows.values()) for k in ("miss", "correct", "wrong_type")}
        for row in (*rows.values(), total):
            row[mode]["wrong_type_rate"] = row[mode]["wrong_type"] / row["support"] if row["support"] else None
    return {"all_faults": total, "by_actual": rows}


def compare_predictions(actual, robots, predictions, names, rows):
    sparse, cubes = {}, {}
    for robot in np.unique(robots):
        mask = robots == robot
        values = paired_counts(actual[mask], predictions[CONTROL][mask], predictions[CANDIDATE][mask], len(names))
        cube = counts.paired_cube(values, len(names), int(mask.sum()))
        for mode, axis in zip(MODES, (2, 1), strict=True):
            _check_matrix(cube.sum(axis), rows[mode]["holdout_metrics"]["asset_error_analysis"]["per_asset"][robot])
        sparse[str(robot)], cubes[str(robot)] = values, cube
    full = sum(cubes.values())
    for mode, axis in zip(MODES, (2, 1), strict=True):
        _check_matrix(full.sum(axis), rows[mode]["holdout_metrics"])
    summary = counts.sensitivity(cubes, names)
    # These two axes represent this experiment's control and equal-run predictions.
    for subset in (summary["full"], *summary["exclude_one"].values()):
        subset[CONTROL] = subset.pop(counts.BASE)
        subset[CANDIDATE] = subset.pop(counts.ADJUSTED)
        for mode in (*MODES, "delta"):
            subset[mode]["wrong_fault_type_rate"] = (subset[mode]["wrong_fault_type_rows"] / subset["fault_rows"]
                                                     if subset["fault_rows"] else None)
    return {"by_robot": sparse, "sensitivity": summary, "fault_outcomes": fault_outcomes(full, names),
            "robot_fault_totals": {r: fault_outcomes(c, names)["all_faults"] for r, c in cubes.items()}}


def replay(folder, data, plan, part, item):
    seed, names = part["split_seed"], plan["class_order"]
    split = folder / f"split-{seed}"
    child = _read(split / "weight_partition.json", item["report_sha256"])
    rows = child["experiments"]
    held = np.flatnonzero(np.isin(data["groups"], part["holdout_assets"]))
    y, robots = data["y"][held], data["groups"][held]
    if (item["report_file"] != f"split-{seed}/weight_partition.json" or seed != item["split_seed"]
            or seed != child["split_seed"] or set(rows) != set(MODES) or not item["same_native_settings"]
            or not item["control_model_reproduced"] or not item["control_metrics_reproduced"]
            or len(held) != part["holdout_rows"] or array_hash(held) != part["holdout_index_sha256"]
            or array_hash(y) != part["holdout_labels_sha256"] or np.unique(robots).tolist() != part["holdout_assets"]
            or np.isin(robots, part["fit_assets"]).any() or part["weight_sha256"][CONTROL] != part["sample_weight_sha256"]
            or rows[CANDIDATE]["native_parameters"] != rows[CONTROL]["native_parameters"]):
        raise ValueError("changed training settings, partition or holdout")
    features = make_feature_matrix_batched(data["X"][held], data["S"][held])
    frame = policy_frame(features, np.arange(len(held)), plan["feature_policy"])
    del features
    predictions = {}
    for mode in MODES:
        row, sub = rows[mode], split / mode
        manifest = _read(sub / "full.json", row["manifest_sha256"])
        if (any(row[k] != v for k, v in manifest.items()) or row["parameters"] != plan["parameters"]
                or row["class_order"] != names or row["feature_policy"] != plan["feature_policy"]
                or row["actual_iterations"] != plan["rounds"] or not row["reloaded_scores_match"]
                or any(row[k] != part[k] for k in ("fit_index_sha256", "fit_labels_sha256"))
                or row["sample_weight_sha256"] != part["weight_sha256"][mode]):
            raise ValueError("unexpected manifest, weights or training policy")
        path = sub / "full.lgb.txt"
        _check(path, row["model_sha256"])
        model = lgb.Booster(model_file=str(path))
        reference.check_native(model.params, CONTROL, plan["rounds"], len(names))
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
    path = folder / "weight_report.json"
    digest = file_sha256(path)
    report = _read(path, digest)
    plan = _read(folder / "run_plan.json", report["plan_sha256"])
    lineage = plan["lineage_sha256"]
    if (report["schema"] != "servicerobot.diagnosis.equal_runs_report.v1"
            or plan["schema"] != "servicerobot.diagnosis.equal_runs_plan.v1"
            or report["completed_fits"] != 4 or not report["input_hashes_unchanged"]
            or any(report[k] != v or plan[k] != v for k, v in SCOPE.items())
            or plan["parameters"] != reference.configurations(80)[CONTROL] or plan["rounds"] != 80
            or plan["candidate_policy"] != POLICY or plan["modes"] != list(MODES)
            or plan["feature_policy"]["policy"] != "full" or plan["weight_mode"] != POLICY["base"]
            or lineage["tree_report.json"] != TREE_HASH or lineage["run_ranks_report.json"] != RUN_HASH
            or [p["split_seed"] for p in plan["partitions"]] != list(reference.SPLIT_SEEDS)):
        raise ValueError("expected complete frozen comparison")
    for key, expected in lineage.items():
        if key.endswith(".py"):
            _check(ROOT / "src" / key, expected)
    _check(npz, lineage["training_windows"])
    data = load_dataset(npz, with_features=False)
    results = []
    for part, item in zip(plan["partitions"], report["completed_partitions"], strict=True):
        pair = replay(folder, data, plan, part, item)
        results.append(pair)
        print(f"split={part['split_seed']} replay=verified changed={pair['sensitivity']['full']['transitions']['changed']}")
    _check(path, digest)
    _check(folder / "run_plan.json", report["plan_sha256"])
    _check(npz, lineage["training_windows"])
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write_json(target, {"schema": "servicerobot.diagnosis.equal_run_pairs.v1", **SCOPE,
                        "report_sha256": digest, "script_sha256": file_sha256(Path(__file__)),
                        "class_order": plan["class_order"], "columns": ["actual", *MODES, "windows"],
                        "delta": "candidate_minus_control_before_rounding", "macro_f1": "fixed_nine_zero_division_0",
                        "wrong_type_rate_denominator": "all_actual_faults_in_scope_including_misses",
                        "partitions": results, "resources": {"elapsed_seconds": round(time.perf_counter() - start, 4),
                        "platform": sys.platform, "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    audit(**vars(parser.parse_args()))
