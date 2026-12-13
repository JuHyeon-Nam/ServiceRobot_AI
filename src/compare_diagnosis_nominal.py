"""Fixed paired nominal-context experiment on two previously used Training splits."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from numbers import Integral
from pathlib import Path

from benchmark_diagnosis import benchmark, validate_output, write_json
from diagnosis_evaluation import asset_holdout, class_support_audit
from diagnosis_nominal import CONTEXT_ENCODINGS, context_encoding_spec
from stress_diagnosis import focus_error_concentration
from train_diagnosis import (DATA_KINDS, ROOT, file_sha256, load_dataset, record_event,
                             validate_label_coverage, validate_metadata_contract)

SPLIT_SEEDS = (100, 2026)


def compare(data_dir: Path, output: Path, serving_dir: Path, reference_report: Path, *,
            rounds: int = 80, data_kind: str = "unspecified") -> dict:
    if (isinstance(rounds, bool) or not isinstance(rounds, Integral) or not 1 <= rounds <= 80
            or data_kind not in DATA_KINDS):
        raise ValueError("invalid fixed round budget or data kind")
    rounds = int(rounds)
    validate_output(data_dir, output, serving_dir)
    inputs = {"training_windows": data_dir / "enhanced_train.npz",
              "dataset_metadata": data_dir / "enhanced_meta.json", "reference_report": reference_report,
              "serving_dataset_metadata": serving_dir / "enhanced_meta.json",
              "serving_model_metadata": serving_dir / "robot_pdm_enhanced_meta.json"}
    inputs.update({name: ROOT / "src" / name for name in
                   ("compare_diagnosis_nominal.py", "diagnosis_nominal.py", "benchmark_diagnosis.py",
                    "diagnosis_features.py", "stress_diagnosis.py", "train_diagnosis.py",
                    "diagnosis_evaluation.py", "pdm_runtime.py")})
    hashes = {name: file_sha256(path) for name, path in inputs.items()}
    metadata, serving_dataset, serving_model = [json.loads(inputs[key].read_text(encoding="utf-8"))
        for key in ("dataset_metadata", "serving_dataset_metadata", "serving_model_metadata")]
    names = validate_metadata_contract(metadata, serving_dataset, serving_model)
    encodings = {e: context_encoding_spec(metadata, e) for e in CONTEXT_ENCODINGS}
    reference = json.loads(reference_report.read_text(encoding="utf-8"))
    if (reference.get("schema") != "servicerobot.diagnosis.ablation_report.v1"
            or reference.get("diagnostic_only") is not True
            or any(reference.get("plan", {}).get("lineage_sha256", {}).get(k) != hashes[k]
                   for k in ("training_windows", "dataset_metadata"))):
        raise ValueError("reference must be an ablation report from the same Training dataset")
    saved = reference.get("completed_partitions", [])
    if len(saved) != 2 or {p["split_seed"] for p in saved} != set(SPLIT_SEEDS):
        raise ValueError("nominal comparison requires the two predeclared completed partitions")
    controls = {}
    for seed in SPLIT_SEEDS:
        item = next(p for p in saved if p["split_seed"] == seed)
        relative = f"split-{seed}/diagnostic_report.json"
        if item["report_file"] != relative:
            raise ValueError("unexpected reference partition path")
        path = reference_report.parent / relative
        inputs[f"reference_split_{seed}"] = path
        hashes[f"reference_split_{seed}"] = file_sha256(path)
        child = json.loads(path.read_text(encoding="utf-8"))
        baseline = [r for r in child.get("experiments", []) if r.get("candidate_id") == "normal_all__sqrt_balanced"]
        if (hashes[f"reference_split_{seed}"] != item["report_sha256"] or len(baseline) != 1
                or child.get("budget", {}).get("rounds") != rounds
                or child.get("split", {}).get("seed") != seed
                or child["split"].get("training_seed") != 42
                or any(child.get("lineage_sha256", {}).get(k) != hashes[k]
                       for k in ("training_windows", "dataset_metadata"))
                or baseline[0].get("feature_policy", {}).get("policy") != "full"):
            raise ValueError("reference numeric control/round budget/hash does not match")
        controls[seed] = {"split": child["split"], "row": baseline[0]}
    data = load_dataset(inputs["training_windows"], with_features=False, keep_raw=False)
    validate_label_coverage(data["y"], names, "training")
    partitions = []
    for seed in SPLIT_SEEDS:
        fit, holdout = asset_holdout(data["y"], data["groups"], seed, require_all_classes=True)
        part = {"split_seed": seed, "fit_assets": sorted(set(data["groups"][fit])),
                "holdout_assets": sorted(set(data["groups"][holdout])),
                "fit_rows": len(fit), "holdout_rows": len(holdout),
                "fit_index_sha256": hashlib.sha256(fit.astype("<i8").tobytes()).hexdigest(),
                "holdout_index_sha256": hashlib.sha256(holdout.astype("<i8").tobytes()).hexdigest(),
                "holdout_support": class_support_audit(data["y"][holdout], data["groups"][holdout], names,
                                                       min_rows_per_class=20, min_assets_per_class=2)}
        if any(part[k] != controls[seed]["split"][k]
               for k in ("fit_assets", "holdout_assets", "fit_index_sha256", "holdout_index_sha256")):
            raise ValueError("reference partition differs from the fixed Training indices")
        partitions.append(part)
    del data
    plan = {"schema": "servicerobot.diagnosis.nominal_plan.v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "lineage_sha256": hashes,
            "training_seed": 42, "rounds": rounds, "data_kind": data_kind,
            "normal_ratio": None, "weight_mode": "sqrt_balanced", "feature_policy": "full",
            "context_encodings": encodings, "partitions": partitions, "planned_fits": 4,
            "previously_used_training_partitions": True, "baseline_retrained_for_paired_control": True,
            "early_stopping": False, "fit_eval_set": False, "window_or_label_changed": False,
            "policy_or_seed_search": False, "vocabulary_or_normalization_fitted": False}
    validate_output(data_dir, output, serving_dir)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run_plan.json", plan)
    record_event(output, "nominal_run_started", plan=plan)
    completed = []
    try:
        print("Predeclared four fits: numeric vs nominal context, splits 100/2026", flush=True)
        for part in partitions:
            if hashes != {name: file_sha256(path) for name, path in inputs.items()}:
                raise ValueError("nominal inputs changed before a partition fit")
            seed = part["split_seed"]
            child = output / f"split-{seed}"
            result = benchmark(data_dir, child, serving_dir, rounds=rounds, seed=42, split_seed=seed,
                               normal_ratios=(None,), weight_modes=("sqrt_balanced",),
                               feature_policies=("full",), context_encodings=CONTEXT_ENCODINGS, data_kind=data_kind)
            if any(result["split"][k] != part[k] for k in
                   ("fit_assets", "holdout_assets", "fit_index_sha256", "holdout_index_sha256")):
                raise ValueError("nominal child split differs from the saved plan")
            rows = [{"candidate_id": r["candidate_id"], "context_encoding": r["context_encoding"]["encoding"],
                     "holdout_metrics": {k: r["holdout_metrics"][k] for k in
                                         ("accuracy", "macro_f1", "normal_false_alarm_rate", "fault_miss_rate")},
                     "focus_class_metrics": r["holdout_metrics"]["per_class"]["E-INF-E"],
                     "focus_errors": focus_error_concentration(r["holdout_metrics"])} for r in result["experiments"]]
            reproduced = result["experiments"][0]["holdout_metrics"] == controls[seed]["row"]["holdout_metrics"]
            completed.append({"split_seed": seed, "experiments": rows,
                              "numeric_control_reproduces_previous_metrics": reproduced,
                              "report_file": f"split-{seed}/diagnostic_report.json",
                              "report_sha256": file_sha256(child / "diagnostic_report.json")})
            record_event(output, "nominal_partition_completed", split_seed=seed, completed_fits=len(rows),
                         numeric_control_reproduced=reproduced)
        if hashes != {name: file_sha256(path) for name, path in inputs.items()}:
            raise ValueError("nominal inputs changed during execution")
        report = {"schema": "servicerobot.diagnosis.nominal_report.v1", "plan": plan,
                  "completed_at_utc": datetime.now(timezone.utc).isoformat(), "completed_partitions": completed,
                  "completed_fits": sum(len(p["experiments"]) for p in completed), "input_hashes_unchanged": True,
                  "diagnostic_only": True, "automatic_selection": False, "automatic_promotion": False,
                  "official_validation_evaluated": False, "operating_model_evaluated": False,
                  "limitations": ["reused_exploratory_holdouts_not_a_new_final_test",
                                  "categorical_fit_policy_requires_explicit_artifact_metadata",
                                  "legacy_encoding_may_include_historical_validation_vocabulary",
                                  "rare_class_support_limits_unchanged", "no_pooled_independent_score"]}
        write_json(output / "nominal_report.json", report)
        record_event(output, "nominal_run_completed", completed_fits=report["completed_fits"])
    except Exception as error:
        record_event(output, "nominal_run_failed", error_type=type(error).__name__, detail=str(error))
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
    compare(args.data_dir, args.output, args.serving_dir, args.reference_report,
            rounds=args.rounds, data_kind=args.data_kind)


if __name__ == "__main__":
    main()
