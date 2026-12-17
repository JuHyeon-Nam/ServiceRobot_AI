"""Audit time concentration on the saved Training fit memberships, without fitting."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd

from audit_diagnosis_temporal import load_descriptors
from benchmark_centered import array_hash, spec_hash
from benchmark_diagnosis import validate_output, write_json
from benchmark_hierarchy import SPLIT_SEEDS
from diagnosis_fit_runs import MAX_GAP_NS, summarize_fit
from diagnosis_temporal import history_span_bound
from train_diagnosis import ROOT, file_sha256, record_event, validate_metadata_contract

RECORDED_PARENT = "e370d725e91817ee4871fd3ed5366efc5f85ea87997c71ad554c9cdccaed12dc"
RULE = {"unit": "retained_fit_target_windows", "order": ["robot_id", "target_utc_ns"],
        "cut_on_robot_change": True, "cut_on_label_change": True,
        "cut_on_gap_strictly_above_ns": MAX_GAP_NS, "duplicate_robot_time": "reject",
        "include_normal": True, "fill_missing_targets": False,
        "top3": "sum_of_three_largest_run_lengths_or_all_if_fewer",
        "share_denominator": "rows_in_same_cell", "omit_empty_cells": True,
        "length_counts": "run_length_in_windows_to_number_of_runs"}
SCOPE = {"diagnostic_only": True, "sensor_payloads_loaded": False, "model_trained": False,
         "model_evaluated": False, "official_validation_read": False, "automatic_promotion": False}


def _inputs(data_dir, reference):
    paths = {"training_windows": data_dir / "enhanced_train.npz",
             "dataset_metadata": data_dir / "enhanced_meta.json",
             "serving_dataset_metadata": ROOT / "data/processed/enhanced_meta.json",
             "serving_model_metadata": ROOT / "data/processed/robot_pdm_enhanced_meta.json",
             "reference_report": reference, "reference_plan": reference.parent / "run_plan.json"}
    for seed in SPLIT_SEEDS:
        paths[f"reference_split_{seed}"] = reference.parent / f"split-{seed}/weight_partition.json"
    for name in ("audit_diagnosis_fit_runs", "diagnosis_fit_runs", "audit_diagnosis_temporal",
                 "diagnosis_temporal", "inspect_diagnosis_dataset", "build_enhanced_dataset",
                 "train_diagnosis", "benchmark_centered", "benchmark_diagnosis", "benchmark_hierarchy"):
        paths[name + ".py"] = ROOT / "src" / (name + ".py")
    return paths


def _hashes(paths):
    if any(p.is_symlink() or p.parent.is_symlink() for p in paths.values()):
        raise ValueError("expected regular inputs")
    return {k: file_sha256(p) for k, p in paths.items()}


def _reference(paths, hashes):
    if hashes["reference_report"] != RECORDED_PARENT:
        raise ValueError("unexpected robot-weight reference hash")
    parent = json.loads(paths["reference_report"].read_bytes())
    plan = json.loads(paths["reference_plan"].read_bytes())
    if (parent["schema"] != "servicerobot.diagnosis.robot_weights_report.v1" or parent["plan"] != plan
            or parent["completed_fits"] != 4 or not parent["input_hashes_unchanged"] or not parent["diagnostic_only"]
            or parent["official_validation_evaluated"] or parent["operating_model_evaluated"]
            or parent["automatic_selection"] or parent["automatic_promotion"]
            or [p["split_seed"] for p in plan["partitions"]] != list(SPLIT_SEEDS)
            or [p["split_seed"] for p in parent["completed_partitions"]] != list(SPLIT_SEEDS)
            or any(plan["lineage_sha256"][k] != hashes[k] for k in
                   ("training_windows", "dataset_metadata", "serving_dataset_metadata", "serving_model_metadata"))):
        raise ValueError("incompatible reference or dataset hashes")
    for part, result in zip(plan["partitions"], parent["completed_partitions"]):
        seed = part["split_seed"]
        key = f"reference_split_{seed}"
        if (result["report_file"] != f"split-{seed}/weight_partition.json"
                or hashes[key] != result["report_sha256"] or json.loads(paths[key].read_bytes())["split"] != part):
            raise ValueError("incompatible weight partition")
    return plan


def verify_fit(rows, part, names):
    """Use the saved robot lists. Do not search splits or inspect held labels or times."""
    y, groups = rows["y"], rows["groups"].astype(str, copy=False)
    if (y.ndim != 1 or y.dtype.kind not in "iu" or groups.shape != y.shape
            or rows["target_times"].shape != y.shape):
        raise ValueError("misaligned descriptors")
    assets, held = part["fit_assets"], part["holdout_assets"]
    fit = np.flatnonzero(np.isin(groups, assets))
    other = np.flatnonzero(np.isin(groups, held))
    if (not assets or not held or set(assets) & set(held) or len(fit) + len(other) != len(y)
            or len(fit) != part["fit_rows"] or len(other) != part["holdout_rows"]
            or np.unique(groups[other]).tolist() != held
            or array_hash(fit) != part["fit_index_sha256"] or array_hash(other) != part["holdout_index_sha256"]
            or array_hash(y[fit]) != part["fit_labels_sha256"]):
        raise ValueError("robot membership, indices or fit labels differ")
    roster, codes = np.unique(groups[fit], return_inverse=True)
    labels = y[fit]
    table = part["fit_contributions"]
    if (roster.tolist() != assets or set(names) != set(table)
            or (labels < 0).any() or (labels >= len(names)).any()):
        raise ValueError("unexpected fit robots or classes")
    counts = np.zeros((len(names), len(assets)), dtype=np.int64)
    np.add.at(counts, (labels, codes), 1)
    for name, row in zip(names, counts):
        expected = table[name]
        actual = {r: int(n) for r, n in zip(assets, row) if n}
        if (not actual or expected["rows"] != int(row.sum()) or expected["robots"] != len(actual)
                or {r: v["rows"] for r, v in expected["per_robot"].items()} != actual):
            raise ValueError("fit class/robot counts differ")
    info = {k: part[k] for k in ("split_seed", "fit_rows", "fit_assets", "fit_index_sha256", "fit_labels_sha256")}
    return fit, {**info, "fit_assets_sha256": spec_hash(assets), "fit_robot_codes_sha256": array_hash(codes),
                 "fit_counts_sha256": array_hash(counts)}


def audit(data_dir: Path, reference: Path, output: Path):
    validate_output(data_dir, output, ROOT / "data/processed")
    validate_output(reference.parent, output, ROOT / "data/processed")
    started = time.perf_counter()
    paths = _inputs(data_dir, reference)
    hashes = _hashes(paths)
    previous = _reference(paths, hashes)
    meta = json.loads(paths["dataset_metadata"].read_bytes())
    scope = meta["build_scope"]
    if (scope["mode"] != "training_only" or scope["official_validation_read"] is not False
            or scope["official_validation_windows_created"] is not False
            or history_span_bound(meta)["max_adjacent_gap_ns"] != MAX_GAP_NS):
        raise ValueError("expected Training-only 60-second history input")
    names = validate_metadata_contract(meta, json.loads(paths["serving_dataset_metadata"].read_bytes()),
                                       json.loads(paths["serving_model_metadata"].read_bytes()))
    rows, layout, payload = load_descriptors(paths["training_windows"])
    prepared = [verify_fit(rows, part, names) for part in previous["partitions"]]
    plan = {"schema": "servicerobot.diagnosis.fit_runs_plan.v1", **SCOPE,
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "data_kind": previous["data_kind"],
            "lineage_sha256": hashes, "rule": RULE, "rule_sha256": spec_hash(RULE), "class_order": names,
            "partitions": [info for _, info in prepared], "training_rows": layout["rows"],
            "descriptor_payload_bytes": payload, "robot_codes": "zero_based_index_in_fit_assets_in_fit_row_order",
            "counts_order": "class_order_by_fit_assets_little_endian_int64",
            "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}}
    validate_output(data_dir, output, ROOT / "data/processed")
    output.mkdir(parents=True, exist_ok=False)
    plan_path = output / "run_plan.json"
    write_json(plan_path, plan)
    digest = file_sha256(plan_path)
    record_event(output, "audit_started", plan_sha256=digest)
    completed = []
    try:
        for (fit, info), prior in zip(prepared, previous["partitions"]):
            seed = info["split_seed"]
            record_event(output, "partition_started", split_seed=seed)
            result = summarize_fit(rows["y"][fit], rows["groups"][fit], rows["target_times"][fit], names)
            table = prior["fit_contributions"]
            if (result["overall"]["rows"] != len(fit) or set(result["by_robot"]) != set(info["fit_assets"])
                    or any(result["by_class"][c]["rows"] != table[c]["rows"] for c in names)
                    or any({c: cell["rows"] for c, cell in row["by_class"].items()} !=
                           {c: table[c]["per_robot"][robot]["rows"] for c in names if robot in table[c]["per_robot"]}
                           for robot, row in result["by_robot"].items())):
                raise ValueError("run totals differ from fit counts")
            path = output / f"split-{seed}.json"
            write_json(path, {"split_seed": seed, "plan_sha256": digest, **result})
            entry = {"split_seed": seed, "report_file": path.name, "report_sha256": file_sha256(path),
                     "fit_rows": len(fit), "runs": result["overall"]["runs"]}
            completed.append(entry)
            record_event(output, "partition_completed", **entry)
            print(f"split={seed} fit_rows={len(fit)} runs={entry['runs']}", flush=True)
        if (_hashes(paths) != hashes or file_sha256(plan_path) != digest
                or any(file_sha256(output / p["report_file"]) != p["report_sha256"] for p in completed)):
            raise ValueError("inputs, plan or results changed during audit")
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = {"schema": "servicerobot.diagnosis.fit_runs.v1", **SCOPE, "plan_sha256": digest,
                  "completed_at_utc": datetime.now(timezone.utc).isoformat(), "completed_partitions": completed,
                  "input_hashes_unchanged": True, "resources": {
                      "elapsed_seconds": round(time.perf_counter() - started, 4), "platform": sys.platform,
                      "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024},
                  "limitations": ["retained_targets_only_not_raw_history_overlap_or_physical_duration",
                                  "not_independent_failure_events", "no_inference_about_omitted_targets",
                                  "overlapping_fit_sets_not_pooled", "frozen_vocab_may_include_historical_validation",
                                  "descriptor_crc_only_not_full_sensor_payload_crc"]}
        write_json(output / "fit_runs_report.json", report)
        record_event(output, "audit_completed", report_sha256=file_sha256(output / "fit_runs_report.json"))
        return report
    except Exception as error:
        record_event(output, "audit_failed", error_type=type(error).__name__)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.data_dir, args.reference_report, args.output)
