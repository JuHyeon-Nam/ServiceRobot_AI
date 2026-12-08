"""Predeclare robot-partition stress tests; never tune seeds or promote models."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from numbers import Integral
from pathlib import Path

import numpy as np

from benchmark_diagnosis import benchmark, validate_output, write_json
from diagnosis_evaluation import asset_holdout, class_support_audit
from train_diagnosis import (DATA_KINDS, ROOT, file_sha256, load_dataset, record_event,
                             validate_label_coverage, validate_metadata_contract)

NORMAL_RATIOS = (None, 3)
WEIGHT_MODES = ("unweighted", "sqrt_balanced")


def partition_plan(labels, groups, names, seeds, reference_assets):
    """Keep requested order; skip duplicate partitions without searching replacements."""
    if (not seeds or any(isinstance(s, bool) or not isinstance(s, Integral)
            or not 0 <= s <= 2**32 - 64 for s in seeds) or len(set(seeds)) != len(seeds)):
        raise ValueError("split seeds must be unique valid uint32 search starts")
    reference = tuple(sorted(reference_assets))
    if not reference or len(set(reference)) != len(reference) or not set(reference) <= set(groups):
        raise ValueError("reference holdout assets must be unique known robots")
    seen = {reference: "reference"}
    plans = []
    for start_seed in seeds:
        row = {"split_seed": int(start_seed)}
        try:
            fit, holdout = asset_holdout(labels, groups, int(start_seed), require_all_classes=True)
        except ValueError as error:
            plans.append({**row, "status": "unavailable", "detail": str(error)})
            continue
        signature = tuple(sorted(set(groups[holdout])))
        row.update({"fit_assets": sorted(set(groups[fit])), "holdout_assets": list(signature),
                    "fit_rows": len(fit), "holdout_rows": len(holdout),
                    "holdout_support": class_support_audit(labels[holdout], groups[holdout], names,
                                                           min_rows_per_class=20, min_assets_per_class=2),
                    "reference_overlap_assets": sorted(set(signature) & set(reference))})
        if signature in seen:
            row.update({"status": "duplicate_skipped", "duplicate_of": seen[signature]})
        else:
            row["status"] = "planned"
            seen[signature] = int(start_seed)
        plans.append(row)
    unique = [row for row in plans if row["status"] == "planned"]
    overlaps = [{"left_seed": left["split_seed"], "right_seed": right["split_seed"],
                 "shared_holdout_assets": sorted(set(left["holdout_assets"]) & set(right["holdout_assets"]))}
                for i, left in enumerate(unique) for right in unique[i + 1:]]
    return {"partitions": plans, "pairwise_overlap": overlaps,
            "unique_new_partitions": len(unique), "requested_partitions": len(seeds),
            "replacement_seed_search": False, "partition_scores_used": False}


def focus_error_concentration(metrics: dict, class_name: str = "E-INF-E") -> dict:
    """Count concentration from matrices, not confidence or causal attributions."""
    names = metrics["class_order"]
    if class_name not in names or class_name == "정상":
        raise ValueError("focus class must be a declared fault class")
    normal, fault = names.index("정상"), names.index(class_name)

    def counts(value):
        matrix = np.asarray(value, dtype=object)
        if matrix.shape != (len(names), len(names)) or any(
                isinstance(v, bool) or not isinstance(v, Integral) or v < 0 for v in matrix.flat):
            raise ValueError("error concentration requires nonnegative integer confusion matrices")
        return matrix

    total = counts(metrics["confusion_matrix"])
    per_asset = metrics["asset_error_analysis"]["per_asset"]
    aggregate = np.zeros_like(total)
    rows = []
    for asset, report in sorted(per_asset.items()):
        matrix = counts(report["confusion_matrix"])
        aggregate += matrix
        support, missed = int(matrix[fault].sum()), int(matrix[fault, normal])
        rows.append({"asset": asset, "actual_rows": support, "missed_as_normal_rows": missed,
                     "correct_class_rows": int(matrix[fault, fault]),
                     "miss_rate": missed / support if support else None})
    if not np.array_equal(aggregate, total):
        raise ValueError("robot confusion matrices do not sum to the overall matrix")
    misses = int(total[fault, normal])
    for row in rows:
        row["share_of_class_misses"] = row["missed_as_normal_rows"] / misses if misses else None
    return {"class_name": class_name, "actual_rows": int(total[fault].sum()),
            "missed_as_normal_rows": misses,
            "per_asset": sorted(rows, key=lambda row: (-row["missed_as_normal_rows"], row["asset"])),
            "unit": "overlapping_sensor_windows_not_failure_episodes", "causal_claim": False}


def stress(data_dir: Path, output: Path, serving_dir: Path, reference_report: Path, *,
           split_seeds: tuple[int, ...] = (100, 2026), rounds: int = 80,
           data_kind: str = "unspecified") -> dict:
    if (isinstance(rounds, bool) or not isinstance(rounds, Integral) or rounds < 1
            or data_kind not in DATA_KINDS):
        raise ValueError("invalid round budget or data kind")
    # Validate seeds before any input reads, including malformed/unhashable entries.
    if (not split_seeds or any(isinstance(s, bool) or not isinstance(s, Integral)
            or not 0 <= s <= 2**32 - 64 for s in split_seeds)
            or len(set(split_seeds)) != len(split_seeds)):
        raise ValueError("split seeds must be unique valid uint32 search starts")
    validate_output(data_dir, output, serving_dir)
    if reference_report.resolve().is_relative_to(output.resolve()):
        raise ValueError("output must not contain the reference report")
    inputs = {"training_windows": data_dir / "enhanced_train.npz",
              "dataset_metadata": data_dir / "enhanced_meta.json",
              "reference_report": reference_report,
              "serving_dataset_metadata": serving_dir / "enhanced_meta.json",
              "serving_model_metadata": serving_dir / "robot_pdm_enhanced_meta.json"}
    inputs.update({name: ROOT / "src" / name for name in
                   ("stress_diagnosis.py", "benchmark_diagnosis.py", "diagnosis_features.py", "train_diagnosis.py",
                    "diagnosis_evaluation.py", "pdm_runtime.py")})
    hashes = {name: file_sha256(path) for name, path in inputs.items()}
    metadata, serving_dataset, serving_model = [json.loads(inputs[key].read_text(encoding="utf-8"))
        for key in ("dataset_metadata", "serving_dataset_metadata", "serving_model_metadata")]
    names = validate_metadata_contract(metadata, serving_dataset, serving_model)
    reference = json.loads(reference_report.read_text(encoding="utf-8"))
    if (reference.get("schema") != "servicerobot.diagnosis.diagnostic_benchmark.v1"
            or reference.get("diagnostic_only") is not True
            or any(reference.get("lineage_sha256", {}).get(key) != hashes[key]
                   for key in ("training_windows", "dataset_metadata"))):
        raise ValueError("reference must be a diagnostic report from the same Training dataset")
    data = load_dataset(inputs["training_windows"], with_features=False, keep_raw=False)
    validate_label_coverage(data["y"], names, "training")
    ref_fit, ref_holdout = asset_holdout(data["y"], data["groups"], reference["split"]["seed"],
                                       require_all_classes=True)
    if (sorted(set(data["groups"][ref_holdout])) != reference["split"]["holdout_assets"]
            or sorted(set(data["groups"][ref_fit])) != reference["split"]["fit_assets"]):
        raise ValueError("reference robot split does not match the dataset")
    plan = {"schema": "servicerobot.diagnosis.stress_plan.v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "training_seed": 42, "rounds": int(rounds), "lineage_sha256": hashes,
            "normal_ratios": list(NORMAL_RATIOS), "weight_modes": list(WEIGHT_MODES),
            "data_kind": data_kind,
            **partition_plan(data["y"], data["groups"], names, split_seeds,
                             reference["split"]["holdout_assets"])}
    plan["planned_fits"] = plan["unique_new_partitions"] * len(NORMAL_RATIOS) * len(WEIGHT_MODES)
    del data
    validate_output(data_dir, output, serving_dir)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run_plan.json", plan)
    record_event(output, "stress_run_started", plan=plan)
    print(f"Predeclared {plan['unique_new_partitions']} new partitions; {plan['planned_fits']} fits", flush=True)
    completed = []
    try:
        for partition in plan["partitions"]:
            if partition["status"] != "planned":
                continue
            if hashes != {name: file_sha256(path) for name, path in inputs.items()}:
                raise ValueError("stress inputs changed before a partition fit")
            seed = partition["split_seed"]
            result = benchmark(data_dir, output / f"split-{seed}", serving_dir, rounds=int(rounds),
                               seed=42, split_seed=seed, normal_ratios=NORMAL_RATIOS,
                               weight_modes=WEIGHT_MODES, data_kind=data_kind)
            if result["split"]["holdout_assets"] != partition["holdout_assets"]:
                raise ValueError("completed partition differs from the predeclared plan")
            rows = [{"candidate_id": row["candidate_id"],
                     "holdout_metrics": {key: row["holdout_metrics"][key] for key in
                                          ("accuracy", "macro_f1", "normal_false_alarm_rate", "fault_miss_rate")},
                     "focus_errors": focus_error_concentration(row["holdout_metrics"])}
                    for row in result["experiments"]]
            completed.append({"split_seed": seed, "holdout_assets": partition["holdout_assets"],
                              "holdout_support": partition["holdout_support"], "experiments": rows,
                              "report_file": f"split-{seed}/diagnostic_report.json",
                              "report_sha256": file_sha256(output / f"split-{seed}/diagnostic_report.json")})
            record_event(output, "stress_partition_completed", split_seed=seed, completed_fits=len(rows))
        if hashes != {name: file_sha256(path) for name, path in inputs.items()}:
            raise ValueError("stress inputs changed during execution")
        report = {"schema": "servicerobot.diagnosis.stress_report.v1", "plan": plan,
                  "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                  "completed_partitions": completed, "completed_fits": sum(len(r["experiments"]) for r in completed),
                  "input_hashes_unchanged": True, "diagnostic_only": True, "automatic_selection": False,
                  "official_validation_evaluated": False, "automatic_promotion": False,
                  "limitations": ["training_reused_after_exploratory_configuration_design_not_new_final_test",
                                  "holdouts_may_overlap_not_disjoint_cross_validation_folds",
                                  "no_pooled_independent_score_or_significance_claim",
                                  "engineering_support_failures_retained_not_release_gate_waiver",
                                  "legacy_frozen_encoding_may_include_historical_validation_vocabulary"]}
        write_json(output / "stress_report.json", report)
        record_event(output, "stress_run_completed", completed_fits=report["completed_fits"])
    except Exception as error:
        record_event(output, "stress_run_failed", error_type=type(error).__name__, detail=str(error))
        raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--serving-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--split-seeds", nargs="+", type=int, default=[100, 2026])
    parser.add_argument("--rounds", type=int, default=80)
    parser.add_argument("--data-kind", choices=DATA_KINDS, default="unspecified")
    args = parser.parse_args()
    stress(args.data_dir, args.output, args.serving_dir, args.reference_report,
           split_seeds=tuple(args.split_seeds), rounds=args.rounds, data_kind=args.data_kind)


if __name__ == "__main__":
    main()
