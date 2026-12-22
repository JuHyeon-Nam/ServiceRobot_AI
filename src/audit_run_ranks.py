"""Audit run-length sensitivity on the frozen Training fit sensor comparisons only."""
import argparse
from pathlib import Path
import resource
import sys
import time

import numpy as np

import audit_sensor_ranks as source
from audit_diagnosis_fit_runs import _hashes
from audit_diagnosis_temporal import load_descriptors
from audit_robot_sensitivity import _read
from benchmark_centered import array_hash, spec_hash
from benchmark_diagnosis import validate_output, write_json
from diagnosis_fit_runs import MAX_GAP_NS
from diagnosis_run_ranks import checked_layout, compare_robot
from diagnosis_sensor_ranks import COLUMNS
from train_diagnosis import ROOT, file_sha256, load_dataset, record_event

RANKS = ROOT / "docs/experiments/diagnosis-sensor-ranks-20261220"
REPORT = "4e291b1bee072f156ae254fe5ef02c5f7ca800c95d8595c77506f48b290833fb"


def _inputs(data_dir):
    paths, hashes, parent = source._inputs(data_dir)
    report = _read(RANKS / "sensor_ranks_report.json", REPORT)
    plan = _read(RANKS / "run_plan.json", report["plan_sha256"])
    if (hashes != plan["lineage_sha256"] or not report["input_hashes_unchanged"]
            or any(obj[k] != v for obj in (report, plan) for k, v in source.SCOPE.items())
            or parent["class_order"] != plan["class_order"]
            or plan["columns"] != {str(i): k for i, k in enumerate(COLUMNS, 150)}):
        raise ValueError("recorded source, scope or columns changed")
    more = {"ranks_report": RANKS / "sensor_ranks_report.json", "ranks_plan": RANKS / "run_plan.json",
            "audit_run_ranks.py": Path(__file__), "diagnosis_run_ranks.py": ROOT / "src/diagnosis_run_ranks.py"}
    expected = {"ranks_report": REPORT, "ranks_plan": report["plan_sha256"]}
    for item in report["completed_partitions"]:
        seed = item["split_seed"]
        more[f"ranks_{seed}"] = RANKS / f"split-{seed}.json"
        expected[f"ranks_{seed}"] = item["report_sha256"]
    extra = _hashes(more)
    if any(extra[k] != v for k, v in expected.items()):
        raise ValueError("sensor rank evidence differs")
    return paths | more, hashes | extra, parent, plan


def _prepare(paths, hashes, parent, prior):
    rows, _, _ = load_descriptors(paths["training_windows"])
    parts, inputs = [], {}
    names = parent["class_order"]
    for part, frozen in zip(parent["partitions"], prior["partitions"], strict=True):
        seed = part["split_seed"]
        runs = _read(paths[f"audit_split_{seed}"], hashes[f"audit_split_{seed}"])
        base = _read(paths[f"ranks_{seed}"], hashes[f"ranks_{seed}"])
        info, fit = source.prepare_fit(rows, part, runs, names)
        if (info != frozen or runs["plan_sha256"] != hashes["audit_plan"]
                or base["plan_sha256"] != hashes["ranks_plan"] or base["split_seed"] != seed
                or set(base["by_robot"]) != set(info["robots"])):
            raise ValueError("fit inputs or reference robots differ")
        order, cells = checked_layout(rows["y"][fit], rows["groups"][fit], rows["target_times"][fit],
                                      names, runs["by_robot"])
        ordered = fit[order]
        parts.append({**info, "ordered_index_sha256": array_hash(ordered), "fit_cells": len(cells),
                      "fit_runs": sum(map(len, cells.values())),
                      "lengths_sha256": spec_hash([[r, k, v] for (r, k), v in sorted(cells.items())])})
        inputs[seed] = ordered, cells, base["by_robot"]
    return parts, inputs, (rows["y"], rows["groups"])


def _partition(data, part, names, ordered, cells, base):
    if array_hash(ordered) != part["ordered_index_sha256"]:
        raise ValueError("time-ordered fit changed")
    robots = {}
    groups = data["groups"][ordered]
    for robot, expected in part["robots"].items():
        ids = ordered[groups == robot]
        if array_hash(np.sort(ids)) != expected["robot_index_sha256"]:
            raise ValueError("robot membership changed")
        robots[robot] = compare_robot(data, ids, robot, cells, names, base[robot])
    return robots


def audit(data_dir: Path, output: Path):
    start = time.perf_counter()
    for folder in (data_dir, RANKS, source.SOURCE, source.RUNS):
        validate_output(folder, output, source.SERVING)
    paths, hashes, parent, prior = _inputs(data_dir)
    parts, inputs, descriptors = _prepare(paths, hashes, parent, prior)
    plan = {"schema": "servicerobot.diagnosis.run_ranks_plan.v1", **source.SCOPE,
            "lineage_sha256": hashes, "partitions": parts, "max_gap_ns": MAX_GAP_NS,
            **{k: prior[k] for k in ("class_order", "columns", "fault", "normal", "ties")},
            "weight": "one_over_run_length_on_both_sides",
            "denominator": "fault_runs_times_normal_runs_including_ties",
            "direction": "sign_of_exact_greater_minus_less_zero_is_not_a_reversal",
            "effect": "greater_minus_less_over_all_mass", "tie_rate": "equal_over_all_mass",
            "precision": "float32_exact_ties_integer_lcm_mass_fraction_check_float64_display",
            "checks": ["full_fit_length_histograms", "recorded_window_counts", "exact_per_run_search"],
            "environment": {"python": sys.version.split()[0], "numpy": np.__version__}}
    validate_output(data_dir, output, source.SERVING)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run_plan.json", plan)
    digest = file_sha256(output / "run_plan.json")
    record_event(output, "audit_started", plan_sha256=digest)
    completed = []
    try:
        data = load_dataset(paths["training_windows"], with_features=False)
        if not all(np.array_equal(data[k], v) for k, v in zip(("y", "groups"), descriptors)):
            raise ValueError("dataset changed after preflight")
        del descriptors
        for part in parts:
            seed = part["split_seed"]
            robots = _partition(data, part, plan["class_order"], *inputs[seed])
            columns = [v for robot in robots.values() for v in robot["columns"].values()]
            path = output / f"split-{seed}.json"
            write_json(path, {"plan_sha256": digest, "split_seed": seed, "by_robot": robots})
            item = {"split_seed": seed, "report_file": path.name, "report_sha256": file_sha256(path),
                    "robots": len(robots), "checked_columns": len(columns),
                    "reversals": sum(c["reversed"] for c in columns),
                    "all_ties": sum(c["window"]["equal"] == c["window"]["pairs"] for c in columns)}
            completed.append(item)
            record_event(output, "partition_completed", **item)
            print(f"split={seed} checked={len(columns)} reversed={item['reversals']} all_ties={item['all_ties']}",
                  flush=True)
        if file_sha256(output / "run_plan.json") != digest or _hashes(paths) != hashes:
            raise ValueError("inputs or plan changed")
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = {"schema": "servicerobot.diagnosis.run_ranks.v1", **source.SCOPE, "plan_sha256": digest,
                  "completed_partitions": completed, "input_hashes_unchanged": True,
                  "resources": {"elapsed_seconds": round(time.perf_counter() - start, 6), "platform": sys.platform,
                                "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024},
                  "limitations": ["retained_runs_not_physical_failures", "overlapping_training_fits",
                                  "not_feature_selection_or_performance", "legacy_frozen_vocabulary"]}
        path = output / "run_ranks_report.json"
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
