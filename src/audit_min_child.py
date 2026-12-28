"""Check separate fit and held counts for the minimum leaf population experiment."""
import argparse
from collections import Counter
from pathlib import Path
import resource
import sys
import time

import lightgbm as lgb
import numpy as np

import audit_holdout_runs as prior
import audit_fit_ranks as fit
import audit_leaf_pairs as leaf
import benchmark_min_child as train
from audit_diagnosis_temporal import load_descriptors
from audit_robot_sensitivity import _read
from audit_run_weight_pairs import _check
from benchmark_centered import metrics_with_assets, policy_frame, robot_scores
from benchmark_diagnosis import write_json
from benchmark_min_child import CONTROL, CANDIDATE, MODES, LIMITS
from pdm_runtime import make_feature_matrix_batched
from train_diagnosis import file_sha256


def _old_axes(values):
    # Keep historical reducers immutable. Their candidate key is positional.
    if set(values) != set(MODES):
        raise ValueError("unexpected model axes")
    return {old: values[new] for old, new in zip(leaf.MODES, MODES, strict=True)}


def _rename(node):
    if isinstance(node, dict):
        if all(k in node for k in leaf.MODES):
            node[CANDIDATE] = node.pop(leaf.CANDIDATE)
        for v in node.values():
            _rename(v)


def _control_counts(robots, *, fit_only=False):
    counts = Counter()
    for robot, cells in robots.items():
        for actual, before, _, n in (cells["paired_counts"] if fit_only else cells):
            counts[robot, actual, before] += n
    return counts


def _control_fit(result):
    def ranks(group):
        return {k: (cell["windows"], cell[CONTROL]) for k, cell in group["by_class"].items()}

    robots = result["by_robot"]
    return (result["windows"], result["confusion_matrix"][CONTROL], ranks(result),
            {robot: ranks(group) for robot, group in robots.items()}, _control_counts(robots, fit_only=True))


def replay(folder, plan, part, item, data, times, baseline, previous_fit):
    seed, names, rounds = part["split_seed"], plan["class_order"], plan["rounds"]
    split = folder / f"split-{seed}"
    child = _read(split / "child_partition.json", item["report_sha256"])
    rows = child["experiments"]
    if (item["report_file"] != f"split-{seed}/child_partition.json" or seed != item["split_seed"]
            or seed != child["split_seed"] or seed != baseline["split_seed"] or seed != previous_fit["split_seed"]
            or baseline["holdout_index_sha256"] != part["holdout_index_sha256"] or set(rows) != set(MODES)
            or not all(item[k] for k in ("only_min_data_in_leaf_changed", "control_model_reproduced",
                                         "control_metrics_reproduced"))
            or rows[CANDIDATE]["native_parameters"] != {
                **rows[CONTROL]["native_parameters"], "min_data_in_leaf": LIMITS[CANDIDATE]}):
        raise ValueError("unexpected partition or native settings")
    train.leaf.verify_control(rows[CONTROL], part)
    held = prior.holdout(data, part)
    y, robots = data["y"][held], data["groups"][held]
    frame = policy_frame(make_feature_matrix_batched(data["X"][held], data["S"][held]),
                         np.arange(len(held)), plan["feature_policy"])
    predictions, sizes, models = {}, {}, {}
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
        if (model.params != row["native_parameters"] or model.current_iteration() != rounds
                or model.num_feature() != 249 or model.num_model_per_iteration() != len(names)):
            raise ValueError("native settings differ")
        models[mode] = model
        sizes[mode] = leaf.tree_sizes(model, leaf.CONTROL, rounds * len(names))
        scores = model.predict(frame, num_threads=plan["replay_threads"])
        metrics = metrics_with_assets(y, scores, robots, names)
        if (metrics != row["holdout_metrics"] or robot_scores(metrics) != row["per_robot_class_metrics"]
                or metrics["macro_f1"] != item["macro_f1"][mode]):
            raise ValueError("replayed metrics differ")
        predictions[mode] = scores.argmax(axis=1)
        _check(path, row["model_sha256"])
    pair = leaf.compare(y, robots, times[held], _old_axes(predictions), names, _old_axes(rows), baseline["runs"])
    if (_control_counts(pair["by_robot"]) != _control_counts(baseline["by_robot"])
            or sizes[CONTROL] != baseline["tree_sizes"][CONTROL]):
        raise ValueError("held control or tree structure changed")
    # No held examples enter the fit ranks, and no fit scores enter held metrics.
    prepared = (*fit.fit_rows(data, part, names), _old_axes(models))
    config = {**plan, "batch_rows": plan["fit_batch_rows"], "prediction_threads": plan["replay_threads"]}
    pair["fit"] = fit._partition(config, part, data, prepared)
    if _control_fit(pair["fit"]) != _control_fit(previous_fit):
        raise ValueError("fit control counts or ranks differ")
    for mode in MODES:
        _check(split / mode / "full.lgb.txt", rows[mode]["model_sha256"])
    _rename(pair)
    return {"split_seed": seed, "holdout_index_sha256": part["holdout_index_sha256"],
            "both_metrics_reproduced": True, "control_runs_reproduced": True,
            "control_fit_reproduced": True, "tree_sizes": sizes, **pair}


def audit(data_dir: Path, folder: Path):
    start = time.perf_counter()
    target = folder / "paired_counts.json"
    if any(p.is_symlink() for p in (folder, *folder.parents)) or target.exists() or target.is_symlink():
        raise ValueError("expected fresh paired output")
    path = folder / "child_report.json"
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
    prior_pairs = _read(paths["published/paired_counts.json"], train.held.PAIRS)["partitions"]
    for part, item, baseline in zip(plan["partitions"], report["completed_partitions"], prior_pairs, strict=True):
        key = f"fit_{part['split_seed']}"
        previous_fit = _read(paths[key], lineage[key])
        pair = replay(folder, plan, part, item, data, descriptors["target_times"], baseline, previous_fit)
        results.append(pair)
        print(f"split={part['split_seed']} windows={part['holdout_rows']} control_runs=verified fit={pair['fit']['windows']} "
              f"changed={pair['sensitivity']['full']['transitions']['changed']}", flush=True)
    _check(path, digest)
    _check(folder / "run_plan.json", report["plan_sha256"])
    if train._hashes(paths) != lineage:
        raise ValueError("inputs changed during replay")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    fit_rule = {**fit.FIT_RULE, "axes": list(MODES), "cell_axes": ["actual", *MODES, "windows"]}
    write_json(target, {"schema": "servicerobot.diagnosis.min_child_pairs.v1", **train.SCOPE,
                        "report_sha256": digest, "script_sha256": file_sha256(Path(__file__)),
                        "class_order": plan["class_order"], "columns": ["actual", *MODES, "windows"],
                        "delta": "candidate_minus_control_before_rounding", "macro_f1": "fixed_nine_zero_division_0",
                        "fault_rate_denominator": "all_actual_faults_in_scope_including_misses",
                        "fit_rule": fit_rule, "run_rule": plan["run_rule"], "partitions": results,
                        "resources": {"elapsed_seconds": round(time.perf_counter() - start, 4),
                                      "platform": sys.platform,
                                      "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    audit(**vars(parser.parse_args()))
