"""Paired offline usage-context ablation on previously declared Training splits."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from numbers import Integral
from pathlib import Path

from benchmark_diagnosis import benchmark, validate_output, write_json
from diagnosis_evaluation import asset_holdout, class_support_audit
from diagnosis_features import context_review, feature_policy_spec
from stress_diagnosis import focus_error_concentration
from train_diagnosis import (DATA_KINDS, ROOT, file_sha256, load_dataset, record_event,
                             validate_label_coverage, validate_metadata_contract)

POLICIES = ("full", "without_usage_context")
SPLIT_SEEDS = (100, 2026)


def ablate(data_dir: Path, output: Path, serving_dir: Path, reference_report: Path, *,
           rounds: int = 80, data_kind: str = "unspecified") -> dict:
    if (isinstance(rounds, bool) or not isinstance(rounds, Integral) or rounds < 1
            or data_kind not in DATA_KINDS):
        raise ValueError("invalid round budget or data kind")
    validate_output(data_dir, output, serving_dir)
    inputs = {"training_windows": data_dir / "enhanced_train.npz",
              "dataset_metadata": data_dir / "enhanced_meta.json", "reference_report": reference_report,
              "serving_dataset_metadata": serving_dir / "enhanced_meta.json",
              "serving_model_metadata": serving_dir / "robot_pdm_enhanced_meta.json"}
    inputs.update({name: ROOT / "src" / name for name in
                   ("ablate_diagnosis.py", "diagnosis_features.py", "benchmark_diagnosis.py", "stress_diagnosis.py",
                    "train_diagnosis.py", "diagnosis_evaluation.py", "pdm_runtime.py")})
    hashes = {name: file_sha256(path) for name, path in inputs.items()}
    metadata, serving_dataset, serving_model = [json.loads(inputs[key].read_text(encoding="utf-8"))
        for key in ("dataset_metadata", "serving_dataset_metadata", "serving_model_metadata")]
    names = validate_metadata_contract(metadata, serving_dataset, serving_model)
    policies = {p: feature_policy_spec(metadata, p) for p in POLICIES}
    reference = json.loads(reference_report.read_text(encoding="utf-8"))
    if (reference.get("schema") != "servicerobot.diagnosis.stress_report.v1"
            or reference.get("diagnostic_only") is not True
            or any(reference.get("plan", {}).get("lineage_sha256", {}).get(key) != hashes[key]
                   for key in ("training_windows", "dataset_metadata"))):
        raise ValueError("reference must be a stress report from the same Training dataset")
    saved = {row["split_seed"]: row for row in reference["completed_partitions"]}
    if set(saved) != set(SPLIT_SEEDS) or len(reference["completed_partitions"]) != len(SPLIT_SEEDS):
        raise ValueError("ablation requires the two predeclared completed stress partitions")
    data = load_dataset(inputs["training_windows"], with_features=False)
    del data["X"]
    validate_label_coverage(data["y"], names, "training")
    partitions, fit_indices = [], {}
    for seed in SPLIT_SEEDS:
        fit, holdout = asset_holdout(data["y"], data["groups"], seed, require_all_classes=True)
        assets = sorted(set(data["groups"][holdout]))
        if assets != saved[seed]["holdout_assets"]:
            raise ValueError("reference holdout robots do not match the Training dataset")
        fit_indices[seed] = fit
        partitions.append({"split_seed": seed, "fit_assets": sorted(set(data["groups"][fit])),
                           "holdout_assets": assets, "fit_rows": len(fit), "holdout_rows": len(holdout),
                           "holdout_support": class_support_audit(data["y"][holdout], data["groups"][holdout], names,
                                                                  min_rows_per_class=20, min_assets_per_class=2)})
    plan = {"schema": "servicerobot.diagnosis.ablation_plan.v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "lineage_sha256": hashes,
            "training_seed": 42, "rounds": int(rounds), "data_kind": data_kind,
            "normal_ratio": None, "weight_mode": "sqrt_balanced", "feature_policies": policies,
            "partitions": partitions, "planned_fits": len(partitions) * len(policies),
            "previously_used_training_partitions": True, "baseline_retrained_for_paired_control": True,
            "policy_chosen_before_context_review": True, "early_stopping": False,
            "normalization_statistics_fitted": False}
    validate_output(data_dir, output, serving_dir)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run_plan.json", plan)
    record_event(output, "ablation_run_started", plan=plan)
    completed = []
    try:
        reviews = {str(seed): context_review(data["S"], data["y"], data["groups"], fit, names, metadata)
                   for seed, fit in fit_indices.items()}
        write_json(output / "context_review.json", reviews)
        record_event(output, "context_review_completed", model_performance_evaluated=False)
        del data, fit_indices
        print(f"Predeclared {plan['planned_fits']} fits: paired full vs usage-context mask", flush=True)
        for partition in partitions:
            if hashes != {name: file_sha256(path) for name, path in inputs.items()}:
                raise ValueError("ablation inputs changed before a partition fit")
            seed = partition["split_seed"]
            child = output / f"split-{seed}"
            result = benchmark(data_dir, child, serving_dir, rounds=int(rounds), seed=42, split_seed=seed,
                               normal_ratios=(None,), weight_modes=("sqrt_balanced",),
                               feature_policies=POLICIES, data_kind=data_kind)
            if result["split"]["holdout_assets"] != partition["holdout_assets"]:
                raise ValueError("ablation split differs from its plan")
            rows = [{"candidate_id": row["candidate_id"], "feature_policy": row["feature_policy"]["policy"],
                     "holdout_metrics": {k: row["holdout_metrics"][k] for k in
                                         ("accuracy", "macro_f1", "normal_false_alarm_rate", "fault_miss_rate")},
                     "focus_class_metrics": row["holdout_metrics"]["per_class"]["E-INF-E"],
                     "focus_errors": focus_error_concentration(row["holdout_metrics"])}
                    for row in result["experiments"]]
            completed.append({"split_seed": seed, "experiments": rows,
                              "report_file": f"split-{seed}/diagnostic_report.json",
                              "report_sha256": file_sha256(child / "diagnostic_report.json")})
            record_event(output, "ablation_partition_completed", split_seed=seed, completed_fits=len(rows))
        if hashes != {name: file_sha256(path) for name, path in inputs.items()}:
            raise ValueError("ablation inputs changed during execution")
        report = {"schema": "servicerobot.diagnosis.ablation_report.v1", "plan": plan,
                  "completed_at_utc": datetime.now(timezone.utc).isoformat(), "completed_partitions": completed,
                  "completed_fits": sum(len(p["experiments"]) for p in completed), "input_hashes_unchanged": True,
                  "context_review_sha256": file_sha256(output / "context_review.json"),
                  "diagnostic_only": True, "automatic_selection": False, "automatic_promotion": False,
                  "official_validation_evaluated": False,
                  "limitations": ["reused_exploratory_training_holdouts_not_a_new_final_test",
                                  "masking_not_causal_proof_or_robot_identity_removal",
                                  "legacy_encoding_may_include_historical_validation_vocabulary",
                                  "rare_class_support_limits_unchanged", "no_pooled_independent_score"]}
        write_json(output / "ablation_report.json", report)
        record_event(output, "ablation_run_completed", completed_fits=report["completed_fits"])
    except Exception as error:
        record_event(output, "ablation_run_failed", error_type=type(error).__name__, detail=str(error))
        raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--serving-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--rounds", type=int, default=80)
    parser.add_argument("--data-kind", choices=DATA_KINDS, default="unspecified")
    args = parser.parse_args()
    ablate(args.data_dir, args.output, args.serving_dir, args.reference_report,
           rounds=args.rounds, data_kind=args.data_kind)


if __name__ == "__main__":
    main()
