"""Audit exact input/target conflicts on saved Training fit robots, not holdout scores."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from numbers import Integral
from pathlib import Path
import platform
import resource
import shutil
import sqlite3
import sys
import time

import numpy as np

from benchmark_diagnosis import validate_output, write_json
from diagnosis_collisions import audit_batches
from diagnosis_evaluation import asset_holdout, class_support_audit
from diagnosis_features import apply_feature_policy, feature_names, feature_policy_spec
from inspect_diagnosis_dataset import inspect_dataset
from pdm_runtime import make_feature_matrix
from train_diagnosis import DATA_KINDS, ROOT, file_sha256, load_dataset, record_event, validate_metadata_contract

POLICIES = ("full", "without_usage_context")
SEEDS = (100, 2026)
MAX_RAW_PAYLOAD_BYTES = 1536 * 1024**2


def audit(data_dir: Path, output: Path, serving_dir: Path, reference_report: Path, *,
          batch_rows=4096, database_mib=2048, data_kind="unspecified"):
    if (any(isinstance(v, bool) or not isinstance(v, Integral) or not low <= v <= high
            for v, low, high in ((batch_rows, 1, 4096), (database_mib, 1, 8192))) or data_kind not in DATA_KINDS):
        raise ValueError("invalid audit resource limits or data kind")
    validate_output(data_dir, output, serving_dir)
    paths = {"training_windows": data_dir / "enhanced_train.npz", "dataset_metadata": data_dir / "enhanced_meta.json",
             "reference_report": reference_report, "serving_dataset_metadata": serving_dir / "enhanced_meta.json",
             "serving_model_metadata": serving_dir / "robot_pdm_enhanced_meta.json"}
    paths.update({name: ROOT / "src" / name for name in
                  ("audit_diagnosis_collisions.py", "diagnosis_collisions.py", "diagnosis_features.py",
                   "diagnosis_evaluation.py", "inspect_diagnosis_dataset.py", "pdm_runtime.py", "train_diagnosis.py")})
    hashes = {name: file_sha256(path) for name, path in paths.items()}
    layout = inspect_dataset(paths["training_windows"])
    if layout["estimates"]["required_array_payload_bytes"] > MAX_RAW_PAYLOAD_BYTES:
        raise ValueError("raw input payload exceeds the declared audit memory budget")
    parent = output.absolute().parent
    while not parent.exists():
        parent = parent.parent
    free = shutil.disk_usage(parent).free
    required = len(POLICIES) * len(SEEDS) * int(database_mib) * 1024**2 + 1024**3
    if free < required:
        raise ValueError("insufficient free disk for four database caps and scratch margin")
    metadata, serving_data, serving_model = [json.loads(paths[key].read_bytes()) for key in
                                            ("dataset_metadata", "serving_dataset_metadata", "serving_model_metadata")]
    names = validate_metadata_contract(metadata, serving_data, serving_model)
    specs = {p: feature_policy_spec(metadata, p) for p in POLICIES}
    reference = json.loads(reference_report.read_bytes())
    if (reference.get("schema") != "servicerobot.diagnosis.ablation_report.v1"
            or reference.get("diagnostic_only") is not True
            or any(reference.get("plan", {}).get("lineage_sha256", {}).get(k) != hashes[k]
                   for k in ("training_windows", "dataset_metadata"))):
        raise ValueError("reference must be a completed ablation of the same Training dataset")
    saved = {p["split_seed"]: p for p in reference["plan"]["partitions"]}
    if set(saved) != set(SEEDS) or len(reference["plan"]["partitions"]) != 2:
        raise ValueError("audit requires the two saved robot partitions")
    data = load_dataset(paths["training_windows"], with_features=False)
    assets, robot_ids = np.unique(data["groups"], return_inverse=True)
    selections, partitions = {}, []
    for seed in SEEDS:
        fit, held = asset_holdout(data["y"], data["groups"], seed, require_all_classes=True)
        fit_assets, held_assets = sorted(set(data["groups"][fit])), sorted(set(data["groups"][held]))
        if fit_assets != saved[seed]["fit_assets"] or held_assets != saved[seed]["holdout_assets"]:
            raise ValueError("saved partition does not match the dataset")
        selections[seed] = np.sort(fit)
        partitions.append({"split_seed": seed, "fit_assets": fit_assets, "holdout_assets": held_assets,
                           "fit_support": class_support_audit(data["y"][fit], data["groups"][fit], names),
                           "fit_rows": len(fit), "holdout_rows": len(held)})
    plan = {"schema": "servicerobot.diagnosis.conflict_plan.v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "saved_training_fit_robots_only", "lineage_sha256": hashes, "data_kind": data_kind,
            "policies": specs, "feature_names": feature_names(metadata), "partitions": partitions,
            "batch_rows": int(batch_rows), "database_cap_bytes": int(database_mib) * 1024**2,
            "sqlite_cache_mib": 8, "raw_payload_budget_bytes": MAX_RAW_PAYLOAD_BYTES,
            "raw_payload_bytes": layout["estimates"]["required_array_payload_bytes"],
            "free_disk_bytes_at_start": free, "free_disk_required_bytes": required,
            "raw_training_arrays_loaded": True, "holdout_feature_rows_audited": 0,
            "label_or_robot_in_fingerprint": False, "policy_search": False}
    validate_output(data_dir, output, serving_dir)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run_plan.json", plan)
    record_event(output, "conflict_audit_started", plan=plan)
    started, results = time.monotonic(), []
    try:
        for partition in partitions:
            seed = partition["split_seed"]
            fit = selections[seed]
            for policy, spec in specs.items():
                print(f"Auditing split {seed} / {policy}: {len(fit)} fit windows", flush=True)

                def batches():
                    for start in range(0, len(fit), int(batch_rows)):
                        indices = fit[start:start + int(batch_rows)]
                        features = make_feature_matrix(data["X"][indices], data["S"][indices])
                        yield (apply_feature_policy(features, spec), data["y"][indices], robot_ids[indices], indices)
                        if start % (int(batch_rows) * 32) == 0:
                            print(f"  processed {min(start + int(batch_rows), len(fit))}/{len(fit)}", flush=True)

                database = output / f"split-{seed}-{policy}.sqlite"
                result = audit_batches(batches(), names, assets.tolist(), database,
                                       batch_rows=int(batch_rows), database_bytes=int(database_mib) * 1024**2)
                result.update({"split_seed": seed, "feature_policy": policy,
                               "database_file": database.name, "database_sha256": file_sha256(database)})
                filename = f"split-{seed}-{policy}.json"
                write_json(output / filename, result)
                results.append({"split_seed": seed, "feature_policy": policy, "report_file": filename,
                                "report_sha256": file_sha256(output / filename),
                                "rows": result["rows"], "conflicting_patterns": result["conflicting_patterns"],
                                "focus_normal": result["focus_normal"]})
                record_event(output, "conflict_view_completed", split_seed=seed, feature_policy=policy,
                             rows=result["rows"], conflicting_patterns=result["conflicting_patterns"])
        if hashes != {name: file_sha256(path) for name, path in paths.items()}:
            raise ValueError("audit inputs changed during execution")
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = {"schema": "servicerobot.diagnosis.conflict_audit.v1", "plan": plan, "results": results,
                  "completed_at_utc": datetime.now(timezone.utc).isoformat(), "input_hashes_unchanged": True,
                  "model_trained": False, "model_performance_evaluated": False, "official_validation_read": False,
                  "operating_model_read": False, "automatic_promotion": False,
                  "environment": {"python": platform.python_version(), "numpy": np.__version__, "sqlite": sqlite3.sqlite_version},
                  "resources": {"elapsed_seconds": round(time.monotonic() - started, 4),
                                "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024},
                  "limitations": ["raw_training_arrays_validated_but_only_fit_features_audited",
                                  "metadata_time_contract_not_raw_history_alignment_verification",
                                  "two_fit_sets_overlap_not_independent_evidence",
                                  "exact_float32_conflicts_not_approximate_similarity_or_label_noise_proof",
                                  "no_conflicts_does_not_prove_generalization",
                                  "legacy_encoding_may_include_historical_validation_vocabulary"]}
        write_json(output / "conflict_audit.json", report)
        record_event(output, "conflict_audit_completed", completed_views=len(results))
        return report
    except Exception as error:
        record_event(output, "conflict_audit_failed", error_type=type(error).__name__, detail=str(error))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--serving-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--batch-rows", type=int, default=4096)
    parser.add_argument("--database-mib", type=int, default=2048)
    parser.add_argument("--data-kind", choices=DATA_KINDS, default="unspecified")
    args = parser.parse_args()
    audit(args.data_dir, args.output, args.serving_dir, args.reference_report,
          batch_rows=args.batch_rows, database_mib=args.database_mib, data_kind=args.data_kind)


if __name__ == "__main__":
    main()
