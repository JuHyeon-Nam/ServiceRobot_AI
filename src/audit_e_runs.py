"""Replay the fixed 40 vs 20 models before aggregating E-INF-E decision changes."""
import argparse
from pathlib import Path
import resource
import sys
import time

import lightgbm as lgb
import numpy as np

import audit_small_child as previous
import benchmark_small_child as train
from audit_diagnosis_temporal import load_descriptors
from audit_holdout_runs import SCOPE, SERVING, holdout
from audit_leaf_pairs import compare, tree_sizes
from audit_rare_rounds import _frame
from audit_robot_sensitivity import _read
from audit_run_weight_pairs import _check
from benchmark_centered import metrics_with_assets, robot_scores
from benchmark_diagnosis import validate_output, write_json
from benchmark_small_child import CONTROL, CANDIDATE, MODES
from diagnosis_e_runs import RULE, summarize
from diagnosis_rare_rounds import check_scores
from train_diagnosis import ROOT, file_sha256, record_event

SOURCE = ROOT / "docs/experiments/diagnosis-small-child-20261231"
REPORT = "21f47fe8cbfc37a9f33d54b233df7613728d529355247357ed89781c88e42539"
PAIRS = "1d7ddbc8a568579e111e4953e03f7ae5eab3019d679781ac59987fa3d8baa480"


def _prepare(data_dir, models):
    expected, paths, data, indices = train._prepare(data_dir)
    hashes = dict(expected["lineage_sha256"])

    def evidence(name, digest):
        for prefix, root in (("recorded/", SOURCE), ("saved/", models)):
            paths[prefix + name] = root / name
            hashes[prefix + name] = digest
            _check(root / name, digest)
        return _read(SOURCE / name, digest)

    report = evidence("child_report.json", REPORT)
    plan = evidence("run_plan.json", report["plan_sha256"])
    paired = evidence("paired_counts.json", PAIRS)
    names = plan["class_order"]
    if (plan != {**expected, "created_at_utc": plan["created_at_utc"]}
            or report["completed_fits"] != 4 or not report["input_hashes_unchanged"]
            or paired["report_sha256"] != REPORT or paired["class_order"] != names
            or paired["columns"] != ["actual", *MODES, "windows"] or plan["rounds"] != 80
            or paired["run_rule"] != plan["run_rule"] or RULE["max_gap_ns"] != plan["run_rule"]["max_gap_ns"]
            or any(obj[k] != v for obj in (report, plan, paired) for k, v in train.SCOPE.items())):
        raise ValueError("unexpected training evidence")
    descriptors, _, _ = load_descriptors(paths["training_windows"])
    if not all(np.array_equal(data[k], descriptors[k]) for k in ("groups", "y")):
        raise ValueError("timestamp descriptors misaligned")
    prepared = {}
    for part, item, pair in zip(plan["partitions"], report["completed_partitions"], paired["partitions"], strict=True):
        seed = part["split_seed"]
        sub = f"split-{seed}"
        child = evidence(f"{sub}/child_partition.json", item["report_sha256"])
        rows = child["experiments"]
        held = holdout(data, part)
        if (any(obj["split_seed"] != seed for obj in (pair, child, item))
                or pair["holdout_index_sha256"] != part["holdout_index_sha256"]
                or not np.array_equal(held, indices[seed][1]) or set(rows) != set(MODES)
                or not item["only_min_data_in_leaf_changed"] or not pair["both_metrics_reproduced"]
                or rows[CANDIDATE]["native_parameters"] != {
                    **rows[CONTROL]["native_parameters"], "min_data_in_leaf": train.LIMITS[CANDIDATE]}):
            raise ValueError("split or native configuration changed")
        train.leaf.verify_control(rows[CONTROL], part)
        weights = {}
        for mode in MODES:
            row = rows[mode]
            manifest = evidence(f"{sub}/{mode}/full.json", row["manifest_sha256"])
            if (any(row[k] != v for k, v in manifest.items()) or row["parameters"] != plan["parameters"][mode]
                    or row["class_order"] != names or row["feature_policy"] != plan["feature_policy"]
                    or row["actual_iterations"] != plan["rounds"] or not row["reloaded_scores_match"]
                    or any(row[k] != part[k] for k in ("fit_index_sha256", "fit_labels_sha256", "sample_weight_sha256"))):
                raise ValueError("manifest differs")
            key = f"{sub}/{mode}/full.lgb.txt"
            paths[key], hashes[key] = models / key, row["model_sha256"]
            weights[mode] = paths[key]
        prepared[seed] = held, weights, rows, pair
    for script in ("audit_small_child.py", "diagnosis_e_runs.py", "audit_e_runs.py"):
        paths[script] = ROOT / "src" / script
        hashes[script] = paired["script_sha256"] if script == "audit_small_child.py" else file_sha256(paths[script])
    if train._hashes(paths) != hashes:
        raise ValueError("changed replay inputs")
    audit_plan = {"schema": "servicerobot.diagnosis.e_runs_plan.v1", **SCOPE,
                  "lineage_sha256": hashes, "rule": RULE, "modes": list(MODES),
                  "data_kind": plan["data_kind"], "environment": plan["environment"], "class_order": names,
                  "feature_policy": plan["feature_policy"], "run_rule": plan["run_rule"],
                  "threads": plan["replay_threads"], "rounds": plan["rounds"], "partitions": plan["partitions"]}
    return audit_plan, paths, data, descriptors["target_times"], prepared


def replay(plan, part, data, times, inputs):
    held, weights, rows, reference = inputs
    names, rounds = plan["class_order"], plan["rounds"]
    if not np.array_equal(held, holdout(data, part)):
        raise ValueError("holdout order changed")
    y, robots, stamps = data["y"][held], data["groups"][held], times[held]
    frame = _frame(data, held, plan["feature_policy"])
    predictions = {}
    for mode in MODES:
        row, path = rows[mode], weights[mode]
        _check(path, row["model_sha256"])
        model = lgb.Booster(model_file=str(path))
        train.check_native(model.params, mode, rounds, len(names))
        if (model.params != row["native_parameters"] or model.current_iteration() != rounds
                or model.num_feature() != 249 or model.num_model_per_iteration() != len(names)
                or tree_sizes(model, CONTROL, rounds * len(names)) != reference["tree_sizes"][mode]):
            raise ValueError("model structure differs")
        scores = check_scores(model.predict(frame, num_threads=plan["threads"]), len(y), len(names))
        metrics = metrics_with_assets(y, scores, robots, names)
        if metrics != row["holdout_metrics"] or robot_scores(metrics) != row["per_robot_class_metrics"]:
            raise ValueError("recorded holdout metrics differ")
        predictions[mode] = scores.argmax(axis=1)

    # Adapt only the two axis names expected by the frozen leaf-budget reducer.
    pair = compare(y, robots, stamps, previous._old_axes(predictions), names,
                   previous._old_axes(rows), reference["runs"])
    previous._rename(pair)
    if any(pair[key] != reference[key] for key in pair):
        raise ValueError("paired windows or run counts differ")
    summary = summarize(y, robots, stamps, predictions[CONTROL], predictions[CANDIDATE], names)
    if summary["holdout_runs"] != sum(v["runs"] for v in pair["runs"]["overall"].values()):
        raise ValueError("run population differs")
    for name, group in summary["by_actual"].items():
        for robot, stats in group["by_robot"].items():
            recorded = pair["runs"]["by_robot"][robot]["by_class"][name]
            if any(stats[k] != recorded[k] for k in ("runs", "windows")):
                raise ValueError("robot support differs")
    return summary


def audit(data_dir: Path, models: Path, output: Path):
    started = time.perf_counter()
    for source in (data_dir, models, ROOT / "docs/experiments"):
        validate_output(source, output, SERVING)
    plan, paths, data, times, prepared = _prepare(data_dir, models)
    validate_output(data_dir, output, SERVING)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "run_plan.json"
    write_json(path, plan)
    digest = file_sha256(path)
    record_event(output, "audit_started", plan_sha256=digest)

    def verify():
        if _read(path, digest) != plan or train._hashes(paths) != plan["lineage_sha256"]:
            raise ValueError("plan or inputs changed")

    completed = []
    try:
        verify()
        for part in plan["partitions"]:
            seed = part["split_seed"]
            result = replay(plan, part, data, times, prepared[seed])
            verify()
            target = output / f"split-{seed}.json"
            write_json(target, {"plan_sha256": digest, "split_seed": seed, **result})
            item = {"split_seed": seed, "report_file": target.name, "report_sha256": file_sha256(target),
                    "metrics_verified": True, "window_pairs_verified": True, "runs_verified": True}
            completed.append(item)
            record_event(output, "partition_completed", **item)
            print(f"split={seed} holdout={result['holdout_windows']} runs={result['holdout_runs']} "
                  "predictions=verified paired_runs=verified", flush=True)
        verify()
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = {"schema": "servicerobot.diagnosis.e_runs_report.v1", **SCOPE,
                  "plan_sha256": digest, "completed_partitions": completed, "input_hashes_unchanged": True,
                  "resources": {"elapsed_seconds": round(time.perf_counter() - started, 4), "platform": sys.platform,
                                "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024}}
        target = output / "e_runs_report.json"
        write_json(target, report)
        record_event(output, "audit_completed", report_sha256=file_sha256(target))
        return report
    except Exception as error:
        record_event(output, "audit_failed", error_type=type(error).__name__, detail=str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    audit(**vars(parser.parse_args()))
