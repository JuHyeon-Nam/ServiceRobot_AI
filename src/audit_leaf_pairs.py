"""Replay a complete leaf-budget comparison on aligned Training windows and runs."""
import argparse
from collections import Counter
from pathlib import Path
import resource
import sys
import time

import lightgbm as lgb
import numpy as np

import audit_holdout_runs as prior
import benchmark_leaf_budget as train
from audit_diagnosis_temporal import load_descriptors
from audit_robot_sensitivity import _read
from audit_run_weight_pairs import _check
from benchmark_centered import metrics_with_assets, policy_frame, robot_scores
from benchmark_diagnosis import write_json
from benchmark_leaf_budget import CONTROL, CANDIDATE, MODES, LIMITS
from pdm_runtime import make_feature_matrix_batched
from train_diagnosis import file_sha256


def _control_view(node):
    if "transitions" in node:
        return {k: node[k] for k in ("runs", "windows", CONTROL)}
    return {key: _control_view(value) for key, value in node.items()}


def _name_axes(node):
    # Only rename actual pairs of prediction axes, never labels or robot names.
    if isinstance(node, dict):
        if all(key in node for key in prior.MODES):
            node[CANDIDATE] = node.pop(prior.MODES[1])
        for value in node.values():
            _name_axes(value)


def compare(y, robots, times, predictions, names, rows, baseline):
    if set(predictions) != set(MODES) or set(rows) != set(MODES):
        raise ValueError("unexpected prediction axes")

    def axes(values):
        return {old: values[new] for old, new in zip(prior.MODES, MODES, strict=True)}

    # The frozen reducers use positional control/candidate axes under their old keys.
    pred = axes(predictions)
    pair = prior.compare_predictions(y, robots, pred, names, axes(rows))
    runs = prior.summarize(y, robots, times, pred, names)
    prior.check_totals(runs, pair, names)
    if _control_view(runs) != _control_view({key: baseline[key] for key in runs}):
        raise ValueError("previous control run outcomes differ")
    pair["runs"] = runs
    _name_axes(pair)
    outcomes = pair["fault_outcomes"]
    for cell in [outcomes["all_faults"], *outcomes["by_actual"].values(), *pair["robot_fault_totals"].values()]:
        for mode in MODES:
            for key in ("miss", "correct"):
                cell[mode][key + "_rate"] = cell[mode][key] / cell["support"] if cell["support"] else None
    return pair


def tree_sizes(model, mode, expected_trees):
    counts = Counter(tree["num_leaves"] for tree in model.dump_model()["tree_info"])
    limit = LIMITS[mode]
    if sum(counts.values()) != expected_trees or min(counts) < 1 or max(counts) > limit:
        raise ValueError("tree count or leaf limit mismatch")
    return {"trees": expected_trees, "at_limit": counts[limit],
            "leaf_histogram": {str(k): v for k, v in sorted(counts.items())}}


def replay(folder, plan, part, item, data, times, baseline):
    seed, names, rounds = part["split_seed"], plan["class_order"], plan["rounds"]
    split = folder / f"split-{seed}"
    child = _read(split / "leaf_partition.json", item["report_sha256"])
    rows = child["experiments"]
    if (item["report_file"] != f"split-{seed}/leaf_partition.json" or seed != item["split_seed"]
            or seed != child["split_seed"] or seed != baseline["split_seed"] or set(rows) != set(MODES)
            or not all(item[k] for k in ("only_num_leaves_changed", "control_model_reproduced",
                                         "control_metrics_reproduced"))
            or rows[CANDIDATE]["native_parameters"] != {**rows[CONTROL]["native_parameters"], "num_leaves": 31}):
        raise ValueError("unexpected partition or native settings")
    train.verify_control(rows[CONTROL], part)
    held = prior.holdout(data, part)
    y, robots = data["y"][held], data["groups"][held]
    frame = policy_frame(make_feature_matrix_batched(data["X"][held], data["S"][held]),
                         np.arange(len(held)), plan["feature_policy"])
    predictions, sizes = {}, {}
    for mode in MODES:
        row, sub = rows[mode], split / mode
        manifest = _read(sub / "full.json", row["manifest_sha256"])
        if (any(row[k] != v for k, v in manifest.items()) or row["parameters"] != plan["parameters"][mode]
                or row["feature_policy"] != plan["feature_policy"] or row["class_order"] != names
                or row["actual_iterations"] != rounds or not row["reloaded_scores_match"]
                or any(row[k] != part[k] for k in ("fit_index_sha256", "fit_labels_sha256", "sample_weight_sha256"))):
            raise ValueError("manifest or training policy mismatch")
        path = sub / "full.lgb.txt"
        _check(path, row["model_sha256"])
        model = lgb.Booster(model_file=str(path))
        train.check_native(model.params, mode, rounds, len(names))
        if model.params != row["native_parameters"] or model.current_iteration() != rounds:
            raise ValueError("native settings differ")
        sizes[mode] = tree_sizes(model, mode, rounds * len(names))
        scores = model.predict(frame, num_threads=2)
        metrics = metrics_with_assets(y, scores, robots, names)
        if (metrics != row["holdout_metrics"] or robot_scores(metrics) != row["per_robot_class_metrics"]
                or metrics["macro_f1"] != item["macro_f1"][mode]):
            raise ValueError("replayed metrics differ")
        predictions[mode] = scores.argmax(axis=1)
        _check(path, row["model_sha256"])
    pair = compare(y, robots, times[held], predictions, names, rows, baseline)
    return {"split_seed": seed, "holdout_index_sha256": part["holdout_index_sha256"],
            "both_metrics_reproduced": True, "control_runs_reproduced": True, "tree_sizes": sizes, **pair}


def audit(data_dir: Path, folder: Path):
    start = time.perf_counter()
    target = folder / "paired_counts.json"
    if any(p.is_symlink() for p in (folder, *folder.parents)) or target.exists() or target.is_symlink():
        raise ValueError("expected fresh paired output")
    path = folder / "leaf_report.json"
    digest = file_sha256(path)
    report = _read(path, digest)
    plan = _read(folder / "run_plan.json", report["plan_sha256"])
    if (report["schema"] != train.REPORT or report["completed_fits"] != 4
            or not report["input_hashes_unchanged"] or any(report[k] != v for k, v in train.SCOPE.items())):
        raise ValueError("expected complete comparison")
    expected, paths, data, _ = train._prepare(data_dir)
    if plan != {**expected, "created_at_utc": plan["created_at_utc"]}:
        raise ValueError("training plan or inputs changed")
    lineage = plan["lineage_sha256"]
    descriptors, _, _ = load_descriptors(paths["training_windows"])
    if not all(np.array_equal(data[k], descriptors[k]) for k in ("groups", "y")):
        raise ValueError("descriptor alignment changed")
    results = []
    for part, item in zip(plan["partitions"], report["completed_partitions"], strict=True):
        key = f"runs_{part['split_seed']}"
        baseline = _read(paths[key], lineage[key])
        pair = replay(folder, plan, part, item, data, descriptors["target_times"], baseline)
        results.append(pair)
        print(f"split={part['split_seed']} windows={part['holdout_rows']} control_runs=verified "
              f"changed={pair['sensitivity']['full']['transitions']['changed']}", flush=True)
    _check(path, digest)
    _check(folder / "run_plan.json", report["plan_sha256"])
    if train._hashes(paths) != lineage:
        raise ValueError("inputs changed during replay")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write_json(target, {"schema": "servicerobot.diagnosis.leaf_pairs.v1", **train.SCOPE,
                        "report_sha256": digest, "script_sha256": file_sha256(Path(__file__)),
                        "class_order": plan["class_order"], "columns": ["actual", *MODES, "windows"],
                        "delta": "candidate_minus_control_before_rounding", "macro_f1": "fixed_nine_zero_division_0",
                        "fault_rate_denominator": "all_actual_faults_in_scope_including_misses",
                        "run_rule": plan["run_rule"], "partitions": results,
                        "resources": {"elapsed_seconds": round(time.perf_counter() - start, 4),
                                      "platform": sys.platform,
                                      "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    audit(**vars(parser.parse_args()))
