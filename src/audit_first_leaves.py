"""Trace true E-RBT-N to the first N and normal trees of the frozen comparison."""
import argparse
from collections import Counter
from pathlib import Path
import resource
import sys
import time

import numpy as np

import audit_rare_rounds as prior
from audit_diagnosis_fit_runs import _hashes
from audit_robot_sensitivity import _read
from audit_run_weight_pairs import _check
from benchmark_centered import array_hash
from benchmark_diagnosis import validate_output, write_json
from benchmark_min_child import MODES, SERVING
from diagnosis_evaluation import class_weights
from diagnosis_first_leaves import FirstRound, summarize_leaves
from diagnosis_rare_rounds import TARGET, _cells
from train_diagnosis import ROOT, file_sha256, record_event

SOURCE = ROOT / "docs/experiments/diagnosis-rare-rounds-20261229"
PLAN = "225933f2f4bd142c48f87bd90e791328a5f70a645754344747e7d62a7cdedace"
REPORT = "cd1a35ea34e733fa9a76224b3ca1be0f1816ffb30ec258436966511972e86b8b"
RULE = {"iteration": 1, "trees": [TARGET, "정상"], "target": TARGET,
        "selection": "union_of_leaves_with_true_target_in_fit_or_holdout",
        "fit_weights": "sqrt_balanced_fit_only_not_native_leaf_weight",
        "round_check": "all_classes_raw_exact_and_softmax_atol_1e-12",
        "route_columns": ["robot", "target_leaf", "normal_leaf", "prediction", "windows"]}


def _prepare(data_dir, models):
    expected, paths, data, prepared = prior._prepare(data_dir, models)
    hashes = dict(expected["lineage_sha256"])

    def evidence(name, digest):
        for label, directory in (("prior/", SOURCE), ("audit/", models.parent / SOURCE.name)):
            key = label + name
            paths[key], hashes[key] = directory / name, digest
            _check(paths[key], digest)
        return _read(SOURCE / name, digest)

    plan = evidence("run_plan.json", PLAN)
    report = evidence("rare_rounds_report.json", REPORT)
    if (plan != expected or report["plan_sha256"] != PLAN or not report["input_hashes_unchanged"]
            or any(report[k] != v for k, v in prior.SCOPE.items())
            or len(plan["class_order"]) != 9 or plan["modes"] != list(MODES)):
        raise ValueError("previous audit contract changed")
    inputs = {}
    for part, item in zip(plan["partitions"], report["completed_partitions"], strict=True):
        seed = part["split_seed"]
        ref = evidence(f"split-{seed}.json", item["report_sha256"])
        if (ref["plan_sha256"] != PLAN or ref["split_seed"] != seed or item["split_seed"] != seed
                or not item["raw_prefixes_verified"] or not item["full_robot_pairs_verified"]):
            raise ValueError("prior split evidence differs")
        ids, boosters, _, _ = prepared[seed]
        weights = class_weights(data["y"][ids["fit"]], "sqrt_balanced")
        if array_hash(weights, "<f8") != part["sample_weight_sha256"]:
            raise ValueError("fit weights changed")
        inputs[seed] = (ids, boosters, ref, weights)
    for name in ("diagnosis_first_leaves.py", "audit_first_leaves.py"):
        paths[name] = ROOT / "src" / name
        hashes[name] = file_sha256(paths[name])
    if _hashes(paths) != hashes:
        raise ValueError("input hashes differ")
    current = {k: plan[k] for k in ("data_kind", "environment", "feature_policy", "class_order", "modes",
                                    "batch_rows", "threads", "partitions")}
    current.update(schema="servicerobot.diagnosis.first_leaves_plan.v1", **prior.SCOPE,
                   lineage_sha256=hashes, rule=RULE)
    return current, paths, data, inputs


def _reference(scope, mode, target):
    counts = Counter()
    for robot, spans in scope["by_mode"][mode].items():
        start, _, hist = spans[0]
        if start != 1:
            raise ValueError("missing first round")
        for row in hist:
            if row[0] == target:
                counts[(robot, *row[:-1])] += row[-1]
    if sum(counts.values()) != scope["actual_target"]:
        raise ValueError("target support changed")
    return counts


def partition(plan, part, data, inputs):
    indices, models, reference, weights = inputs
    names = plan["class_order"]
    columns = [names.index(name) for name in RULE["trees"]]
    target = columns[0]
    batch = plan["batch_rows"]
    first = {m: FirstRound(models[m], len(names), plan["threads"]) for m in MODES}
    result = {m: {"routes": {}, "leaf_counts": [len(v) for v, _ in obj.tables]} for m, obj in first.items()}
    visits = {}
    if array_hash(weights, "<f8") != part["sample_weight_sha256"]:
        raise ValueError("changed fit weights")
    for scope in ("fit", "holdout"):
        ids = indices[scope]
        y, robots = data["y"][ids], data["groups"][ids]
        if (len(ids) != reference[scope]["rows"] or array_hash(ids) != part[scope + "_index_sha256"]
                or array_hash(y) != part[scope + "_labels_sha256"]
                or np.unique(robots).tolist() != part[scope + "_assets"]):
            raise ValueError("changed split membership")
        observed = {m: Counter() for m in MODES}
        routes = {m: Counter() for m in MODES}
        visits[scope] = {m: np.empty((len(ids), 2), dtype=np.int32) for m in MODES}
        for start in range(0, len(ids), batch):
            chunk = slice(start, start + batch)
            frame = prior._frame(data, ids[chunk], plan["feature_policy"])
            mask = y[chunk] == target
            for mode, obj in first.items():
                leaves, scores = obj.replay(frame, fit=scope == "fit")
                visits[scope][mode][chunk] = leaves[:, columns]
                if not mask.any():
                    continue
                # Compare the complete first-round histogram for true N, not final-round false alarms.
                cells = _cells(y[chunk][mask], scores[mask], np.full(mask.sum(), -1))
                for robot, pair, row in zip(robots[chunk][mask].tolist(), leaves[mask][:, columns].tolist(),
                                            cells.tolist(), strict=True):
                    observed[mode][(robot, *row)] += 1
                    routes[mode][robot, pair[0], pair[1], row[1]] += 1
        for mode, obj in first.items():
            if scope == "fit":
                obj.verify_fit()
            if observed[mode] != _reference(reference[scope], mode, target):
                raise ValueError("first-round target histogram differs")
            result[mode]["routes"][scope] = [[*k, n] for k, n in sorted(routes[mode].items())]

    fit = indices["fit"]
    held_target = data["y"][indices["holdout"]] == target
    for mode in MODES:
        result[mode]["trees"] = {
            names[col]: summarize_leaves(visits["fit"][mode][:, i], data["y"][fit], data["groups"][fit],
                                         weights, visits["holdout"][mode][held_target, i], target, len(names))
            for i, col in enumerate(columns)}
    return {"fit_support": np.bincount(data["y"][fit], minlength=len(names)).tolist(), "by_mode": result}


def audit(data_dir: Path, models: Path, output: Path):
    started = time.perf_counter()
    for source in (data_dir, models, models.parent / SOURCE.name, ROOT / "docs/experiments"):
        validate_output(source, output, SERVING)
    plan, paths, data, prepared = _prepare(data_dir, models)
    validate_output(data_dir, output, SERVING)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "run_plan.json"
    write_json(path, plan)
    digest = file_sha256(path)
    record_event(output, "audit_started", plan_sha256=digest)

    def verify():
        if _read(path, digest) != plan or _hashes(paths) != plan["lineage_sha256"]:
            raise ValueError("plan or inputs changed")

    completed = []
    try:
        verify()
        for part in plan["partitions"]:
            seed = part["split_seed"]
            result = partition(plan, part, data, prepared[seed])
            verify()
            target = output / f"split-{seed}.json"
            write_json(target, {"plan_sha256": digest, "split_seed": seed, **result})
            item = {"split_seed": seed, "report_file": target.name, "report_sha256": file_sha256(target),
                    "first_histograms_verified": True, "fit_leaf_counts_verified": True,
                    "raw_and_predictions_verified": True}
            completed.append(item)
            record_event(output, "partition_completed", **item)
            for mode, row in result["by_mode"].items():
                support = [len(row["trees"][name]) for name in RULE["trees"]]
                print(f"split={seed} model={mode} fit={part['fit_rows']} holdout={part['holdout_rows']} "
                      f"verified_trees={len(row['leaf_counts'])} target_leaves={support}", flush=True)
        verify()
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = {"schema": "servicerobot.diagnosis.first_leaves_report.v1", **prior.SCOPE,
                  "plan_sha256": digest, "completed_partitions": completed, "input_hashes_unchanged": True,
                  "resources": {"elapsed_seconds": round(time.perf_counter() - started, 4), "platform": sys.platform,
                                "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024}}
        target = output / "first_leaves_report.json"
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
