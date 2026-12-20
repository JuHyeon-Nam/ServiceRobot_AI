"""Compare fixed history statistics within each E-INF-E fit robot; never train or rank models."""
import argparse
from pathlib import Path
import resource
import sys
import time

import numpy as np

from audit_diagnosis_fit_runs import _hashes, verify_fit
from audit_diagnosis_temporal import load_descriptors
from audit_robot_sensitivity import REPORT, SOURCE, _read
from benchmark_centered import array_hash
from benchmark_diagnosis import validate_output, write_json
from benchmark_hierarchy import SPLIT_SEEDS
from diagnosis_sensor_ranks import CHANNELS, COLUMNS, DYNAMIC, FAULT, NORMAL, compare_robot
from train_diagnosis import ROOT, file_sha256, load_dataset, record_event, validate_metadata_contract

RUNS = ROOT / "docs/experiments/diagnosis-fit-runs-20261217"
SERVING = ROOT / "data/processed"
SCOPE = {"diagnostic_only": True, "model_trained": False, "model_evaluated": False,
         "official_validation_read": False, "holdout_statistics_used": False,
         "feature_selection": False, "automatic_promotion": False}


def _inputs(data_dir):
    report = _read(SOURCE / "weight_report.json", REPORT)
    plan = _read(SOURCE / "run_plan.json", report["plan_sha256"])
    prior = plan["lineage_sha256"]
    paths = {"training_windows": data_dir / "enhanced_train.npz", "dataset_metadata": data_dir / "enhanced_meta.json",
             "serving_dataset_metadata": SERVING / "enhanced_meta.json",
             "serving_model_metadata": SERVING / "robot_pdm_enhanced_meta.json",
             "audit_report": RUNS / "fit_runs_report.json", "audit_plan": RUNS / "run_plan.json",
             "weight_report": SOURCE / "weight_report.json", "weight_plan": SOURCE / "run_plan.json"}
    paths.update({k: ROOT / "src" / k for k in prior if k.endswith(".py")})
    for name in ("audit_sensor_ranks.py", "diagnosis_sensor_ranks.py", "audit_robot_sensitivity.py"):
        paths[name] = ROOT / "src" / name
    for seed in SPLIT_SEEDS:
        paths[f"audit_split_{seed}"] = RUNS / f"split-{seed}.json"
    hashes = _hashes(paths)
    if (any(hashes[k] != prior[k] for k in paths.keys() & prior.keys())
            or hashes["weight_report"] != REPORT or hashes["weight_plan"] != report["plan_sha256"]
            or plan["data_kind"] != "aihub_recorded" or plan["official_validation_evaluated"]
            or [p["split_seed"] for p in plan["partitions"]] != list(SPLIT_SEEDS)):
        raise ValueError("recorded inputs, source or Training scope differ")
    meta = _read(paths["dataset_metadata"], hashes["dataset_metadata"])
    names = validate_metadata_contract(meta, *(_read(paths[k], hashes[k])
                                       for k in ("serving_dataset_metadata", "serving_model_metadata")))
    if (names != plan["class_order"] or tuple(meta["dyn"][i] for i in DYNAMIC) != CHANNELS
            or meta["build_scope"]["mode"] != "training_only" or meta["build_scope"]["official_validation_read"]):
        raise ValueError("incompatible feature or class contract")
    return paths, hashes, plan


def prepare_fit(rows, part, runs, names):
    # The 12-18 table retains per-robot counts; 12-17 also records the number of contributors.
    table = {k: {**v, "robots": runs["by_class"][k]["robots"]} for k, v in part["fit_contributions"].items()}
    fit, info = verify_fit(rows, {**part, "fit_contributions": table}, names)
    if (any(part[k] != v for k, v in info.items()) or runs["split_seed"] != part["split_seed"]
            or set(runs["by_robot"]) != set(part["fit_assets"])):
        raise ValueError("fit roster, codes or counts changed")
    groups = rows["groups"][fit].astype(str, copy=False)
    robots = {}
    for robot in sorted(table[FAULT]["per_robot"]):
        ids = fit[groups == robot]
        summary = {}
        for label in (FAULT, NORMAL):
            cell = runs["by_robot"][robot]["by_class"].get(label)
            reference = table[label]["per_robot"].get(robot)
            if cell is None and reference is None:
                summary[label] = None
                continue
            if (not cell or not reference or any(cell[k] != reference[k] for k in
                                                ("rows", "runs", "top3_rows", "length_counts"))):
                raise ValueError("recorded run distributions differ")
            summary[label] = {k: cell[k] for k in ("rows", "runs", "top3_rows", "top3_share")}
        robots[robot] = {"robot_index_sha256": array_hash(ids), "runs": summary}
    return {**info, "robots": robots}, fit


def _prepare(paths, hashes, parent):
    rows, _, _ = load_descriptors(paths["training_windows"])
    parts, indices = [], {}
    for part in parent["partitions"]:
        seed = part["split_seed"]
        key = f"audit_split_{seed}"
        runs = _read(paths[key], hashes[key])
        if runs["plan_sha256"] != hashes["audit_plan"]:
            raise ValueError("unexpected source run plan")
        info, indices[seed] = prepare_fit(rows, part, runs, parent["class_order"])
        parts.append(info)
    return parts, indices, (rows["y"], rows["groups"])


def _partition(data, fit, part, names):
    if array_hash(fit) != part["fit_index_sha256"] or array_hash(data["y"][fit]) != part["fit_labels_sha256"]:
        raise ValueError("fit membership changed after preflight")
    groups = data["groups"][fit]
    comparisons = {}
    for robot, frozen in part["robots"].items():
        ids = fit[groups == robot]
        if array_hash(ids) != frozen["robot_index_sha256"]:
            raise ValueError("robot order changed after preflight")
        row = compare_robot(data, ids, names)
        for label, key in ((FAULT, "fault_rows"), (NORMAL, "normal_rows")):
            cell = frozen["runs"][label]
            if row[key] != (cell["rows"] if cell else 0):
                raise ValueError("comparison size differs from run audit")
        comparisons[robot] = row
    return comparisons


def audit(data_dir: Path, output: Path):
    start = time.perf_counter()
    for source in (data_dir, SOURCE, RUNS):
        validate_output(source, output, SERVING)
    paths, hashes, parent = _inputs(data_dir)
    parts, indices, descriptors = _prepare(paths, hashes, parent)
    names = parent["class_order"]
    plan = {"schema": "servicerobot.diagnosis.sensor_ranks_plan.v1", **SCOPE, "lineage_sha256": hashes,
            "class_order": names, "fault": FAULT, "normal": NORMAL, "partitions": parts,
            "channels": list(DYNAMIC), "columns": dict(enumerate(COLUMNS, start=150)),
            "quartiles": "linear_float64_from_float32", "ties": "exact_float32",
            "effect": "(fault_greater_minus_fault_less)/all_within_robot_pairs_or_null",
            "checks": ["raw_channel_reduction", "frequency_sweep", "sorted_quartile_interpolation"],
            "environment": {"python": sys.version.split()[0], "numpy": np.__version__}}
    validate_output(data_dir, output, SERVING)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run_plan.json", plan)
    digest = file_sha256(output / "run_plan.json")
    record_event(output, "audit_started", plan_sha256=digest)
    completed = []
    try:
        data = load_dataset(paths["training_windows"], with_features=False)
        if not all(np.array_equal(data[k], v) for k, v in zip(("y", "groups"), descriptors)):
            raise ValueError("dataset rows changed after preflight")
        del descriptors
        for part in parts:
            seed = part["split_seed"]
            robots = _partition(data, indices[seed], part, names)
            path = output / f"split-{seed}.json"
            write_json(path, {"plan_sha256": digest, "split_seed": seed, "by_robot": robots})
            item = {"split_seed": seed, "report_file": path.name, "report_sha256": file_sha256(path),
                    "robots": len(robots), "checked_columns": len(robots) * len(COLUMNS),
                    "fault_rows": sum(r["fault_rows"] for r in robots.values()),
                    "normal_rows": sum(r["normal_rows"] for r in robots.values())}
            completed.append(item)
            record_event(output, "partition_completed", **item)
            print(f"split={seed} robots={len(robots)} fault={item['fault_rows']} normal={item['normal_rows']}", flush=True)
        if file_sha256(output / "run_plan.json") != digest or _hashes(paths) != hashes:
            raise ValueError("audit inputs or plan changed")
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = {"schema": "servicerobot.diagnosis.sensor_ranks.v1", **SCOPE, "plan_sha256": digest,
                  "completed_partitions": completed, "input_hashes_unchanged": True,
                  "resources": {"elapsed_seconds": round(time.perf_counter() - start, 6), "platform": sys.platform,
                                "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024},
                  "limitations": ["overlapping_windows_not_independent_events", "pairs_not_sample_size",
                                  "no_pooled_or_direction_optimized_score", "no_causality_or_generalization_claim"]}
        path = output / "sensor_ranks_report.json"
        write_json(path, report)
        record_event(output, "audit_completed", report_sha256=file_sha256(path))
        return report
    except Exception as error:
        record_event(output, "audit_failed", error_type=type(error).__name__, detail=str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    audit(**vars(parser.parse_args()))
