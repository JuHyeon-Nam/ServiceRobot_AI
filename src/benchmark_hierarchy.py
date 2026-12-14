"""Predeclared Training-only flat vs two-head diagnosis comparison; never promote."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from numbers import Integral
from pathlib import Path
import platform
import resource
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn

from benchmark_diagnosis import validate_output, write_json
from diagnosis_evaluation import asset_error_analysis, asset_holdout, class_support_audit, class_weights, classification_metrics
from diagnosis_hierarchy import compose_scores, head_targets, hierarchy_spec, load_bundle, predict_bundle
from pdm_runtime import make_feature_matrix_batched
from train_diagnosis import (DATA_KINDS, ROOT, dataset_support, file_sha256, load_dataset,
                             record_event, validate_label_coverage, validate_metadata_contract)

SPLIT_SEEDS = (100, 2026)


def parameters(rounds, objective):
    return dict(n_estimators=rounds, learning_rate=0.05, num_leaves=63, max_depth=8,
                min_child_samples=40, colsample_bytree=0.8, reg_lambda=1.0,
                objective=objective, metric="None", random_state=42, n_jobs=2,
                verbosity=-1, deterministic=True, force_col_wise=True)


def metrics_with_assets(labels, scores, groups, names):
    metrics = classification_metrics(labels, scores, names)
    metrics["asset_error_analysis"] = asset_error_analysis(labels, scores.argmax(axis=1), groups, names)
    return metrics


def fit_head(output, role, features, labels, groups, names, rounds):
    expected = np.arange(len(names))
    if not np.array_equal(np.unique(labels), expected):
        raise ValueError("all declared classes must be present in each fit head")
    weights = class_weights(labels, "sqrt_balanced")
    objective = "binary" if role == "binary" else "multiclass"
    model = lgb.LGBMClassifier(**parameters(rounds, objective))
    record_event(output, "hierarchy_fit_started", role=role, rows=len(labels))
    print(f"Fitting {role}: {len(labels)} rows, {rounds} rounds", flush=True)
    started = time.perf_counter()
    model.fit(features, labels, sample_weight=weights)
    if not np.array_equal(model.classes_, expected):
        raise ValueError("native class order differs from the declared head mapping")
    path = output / f"{role}.lgb.txt"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(model.booster_.model_to_string())
    row = {"role": role, "fit_rows": len(labels), "class_order": names,
           "fit_support": dataset_support(labels, groups, names),
           "fit_index_sha256": hashlib.sha256(features.index.to_numpy(dtype="<i8").tobytes()).hexdigest(),
           "fit_labels_sha256": hashlib.sha256(labels.astype("<i8").tobytes()).hexdigest(),
           "sample_weight": {"mode": "sqrt_balanced", "source": "this_head_fit_labels_only",
                             "min": float(weights.min()), "max": float(weights.max()), "mean": float(weights.mean()),
                             "sha256": hashlib.sha256(weights.astype("<f8").tobytes()).hexdigest()},
           "parameters": model.get_params(), "actual_iterations": model.booster_.current_iteration(),
           "model_file": path.name, "model_sha256": file_sha256(path),
           "elapsed_sec": round(time.perf_counter() - started, 4)}
    record_event(output, "hierarchy_fit_completed", **row)
    return model, row


def benchmark(data_dir: Path, output: Path, serving_dir: Path, reference_report: Path, *,
              rounds: int = 80, data_kind: str = "unspecified") -> dict:
    if (isinstance(rounds, bool) or not isinstance(rounds, Integral) or not 1 <= rounds <= 80
            or data_kind not in DATA_KINDS):
        raise ValueError("invalid hierarchy round budget or data kind")
    rounds = int(rounds)
    validate_output(data_dir, output, serving_dir)
    inputs = {"training_windows": data_dir / "enhanced_train.npz", "dataset_metadata": data_dir / "enhanced_meta.json",
              "reference_report": reference_report, "serving_dataset_metadata": serving_dir / "enhanced_meta.json",
              "serving_model_metadata": serving_dir / "robot_pdm_enhanced_meta.json"}
    inputs.update({n: ROOT / "src" / n for n in ("benchmark_hierarchy.py", "diagnosis_hierarchy.py",
                   "benchmark_diagnosis.py", "diagnosis_features.py", "diagnosis_nominal.py",
                   "train_diagnosis.py", "diagnosis_evaluation.py", "pdm_runtime.py")})
    hashes = {k: file_sha256(p) for k, p in inputs.items()}
    metadata, serving_dataset, serving_model = [json.loads(inputs[k].read_text(encoding="utf-8"))
        for k in ("dataset_metadata", "serving_dataset_metadata", "serving_model_metadata")]
    names = validate_metadata_contract(metadata, serving_dataset, serving_model)
    spec = hierarchy_spec(names)
    reference = json.loads(reference_report.read_text(encoding="utf-8"))
    if (reference.get("schema") != "servicerobot.diagnosis.nominal_report.v1"
            or reference.get("diagnostic_only") is not True
            or any(reference.get("plan", {}).get("lineage_sha256", {}).get(k) != hashes[k]
                   for k in ("training_windows", "dataset_metadata"))):
        raise ValueError("hierarchy requires the same Training dataset's nominal comparison reference")
    saved = reference.get("completed_partitions", [])
    if len(saved) != 2 or {p["split_seed"] for p in saved} != set(SPLIT_SEEDS):
        raise ValueError("hierarchy requires exactly the two previously declared splits")
    controls = {}
    for seed in SPLIT_SEEDS:
        item = next(p for p in saved if p["split_seed"] == seed)
        relative = f"split-{seed}/diagnostic_report.json"
        if item["report_file"] != relative:
            raise ValueError("invalid reference child path")
        inputs[f"reference_split_{seed}"] = reference_report.parent / relative
        hashes[f"reference_split_{seed}"] = file_sha256(inputs[f"reference_split_{seed}"])
        child = json.loads(inputs[f"reference_split_{seed}"].read_text(encoding="utf-8"))
        rows = [r for r in child.get("experiments", []) if r.get("candidate_id") == "normal_all__sqrt_balanced"]
        if (hashes[f"reference_split_{seed}"] != item["report_sha256"] or len(rows) != 1
                or child.get("budget", {}).get("rounds") != rounds
                or child.get("split", {}).get("seed") != seed or child["split"].get("training_seed") != 42
                or rows[0].get("parameters") != lgb.LGBMClassifier(**parameters(rounds, "multiclass")).get_params()
                or rows[0].get("context_encoding", {}).get("encoding") != "numeric"
                or rows[0].get("feature_policy", {}).get("policy") != "full"
                or any(child.get("lineage_sha256", {}).get(k) != hashes[k]
                       for k in ("training_windows", "dataset_metadata"))):
            raise ValueError("reference flat control/configuration/hash differs")
        controls[seed] = {"split": child["split"], "metrics": rows[0]["holdout_metrics"]}
    data = load_dataset(inputs["training_windows"], with_features=False)
    validate_label_coverage(data["y"], names, "training")
    partitions, indices = [], {}
    for seed in SPLIT_SEEDS:
        fit, held = asset_holdout(data["y"], data["groups"], seed, require_all_classes=True)
        part = {"split_seed": seed, "fit_assets": sorted(set(data["groups"][fit])),
                "holdout_assets": sorted(set(data["groups"][held])), "fit_rows": len(fit), "holdout_rows": len(held),
                "fit_index_sha256": hashlib.sha256(fit.astype("<i8").tobytes()).hexdigest(),
                "holdout_index_sha256": hashlib.sha256(held.astype("<i8").tobytes()).hexdigest(),
                "holdout_support": class_support_audit(data["y"][held], data["groups"][held], names,
                                                       min_rows_per_class=20, min_assets_per_class=2)}
        if any(part[k] != controls[seed]["split"][k] for k in
               ("fit_assets", "holdout_assets", "fit_index_sha256", "holdout_index_sha256")):
            raise ValueError("reference partition differs from the actual Training indices")
        partitions.append(part)
        indices[seed] = (fit, held)
    features = pd.DataFrame(make_feature_matrix_batched(data.pop("X"), data.pop("S")))
    plan = {"schema": "servicerobot.diagnosis.hierarchy_plan.v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "lineage_sha256": hashes, "contract": spec, "partitions": partitions, "planned_fits": 6,
            "training_seed": 42, "rounds": rounds, "normal_ratio": None, "weight_mode": "sqrt_balanced_per_head",
            "data_kind": data_kind, "data_kind_source": "caller_declared", "early_stopping": False,
            "fit_eval_set": False, "policy_or_seed_search": False, "window_or_label_changed": False,
            "previously_used_training_holdouts": True, "automatic_selection": False, "automatic_promotion": False,
            "environment": {"python": platform.python_version(), "numpy": np.__version__,
                            "pandas": pd.__version__, "lightgbm": lgb.__version__, "scikit_learn": sklearn.__version__}}
    validate_output(data_dir, output, serving_dir)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run_plan.json", plan)
    record_event(output, "hierarchy_run_started", plan=plan)
    started = time.perf_counter()
    completed = []
    try:
        print("Predeclared six native fits: flat/binary/fault_type, splits 100/2026", flush=True)
        for part in partitions:
            if hashes != {k: file_sha256(p) for k, p in inputs.items()}:
                raise ValueError("hierarchy inputs changed before partition fitting")
            seed = part["split_seed"]
            fit, held = indices[seed]
            child = output / f"split-{seed}"
            child.mkdir()
            fit_frame, held_frame = features.iloc[fit], features.iloc[held]
            labels, groups = data["y"][fit], data["groups"][fit]
            flat, flat_row = fit_head(child, "flat", fit_frame, labels, groups, names, rounds)
            flat_metrics = metrics_with_assets(data["y"][held], flat.predict_proba(held_frame), data["groups"][held], names)
            del flat
            binary_y, fault_rows, type_y = head_targets(labels, spec)
            binary, binary_row = fit_head(child, "binary", fit_frame, binary_y, groups, spec["binary_class_order"], rounds)
            binary_scores = binary.predict_proba(held_frame)
            del binary
            fault_type, type_row = fit_head(child, "fault_type", fit_frame.iloc[fault_rows], type_y,
                                            groups[fault_rows], spec["fault_class_order"], rounds)
            type_scores = fault_type.predict_proba(held_frame)
            del fault_type
            joint = compose_scores(binary_scores, type_scores, spec)
            bundle = {"schema": "servicerobot.diagnosis.hierarchy_bundle.v1", "contract": spec,
                      "models": {"binary": binary_row, "fault_type": type_row}}
            bundle_path = child / "hierarchy_bundle.json"
            write_json(bundle_path, bundle)
            restored = load_bundle(bundle_path)
            if not np.array_equal(joint, predict_bundle(restored, held_frame)):
                raise ValueError("reloaded hierarchy predictions differ from the fitted heads")
            del restored
            held_binary, _, _ = head_targets(data["y"][held], spec)
            report = {"schema": "servicerobot.diagnosis.hierarchy_partition.v1", "split": part,
                      "models": [flat_row, binary_row, type_row], "contract": spec,
                      "flat_metrics": flat_metrics,
                      "hierarchical_metrics": metrics_with_assets(data["y"][held], joint, data["groups"][held], names),
                      "binary_metrics": metrics_with_assets(held_binary, binary_scores, data["groups"][held], spec["binary_class_order"]),
                      "binary_fault_but_joint_normal_rows": int(np.count_nonzero((binary_scores.argmax(1) == 1)
                                                                   & (joint.argmax(1) == spec["normal_index"]))),
                      "bundle_file": bundle_path.name, "bundle_sha256": file_sha256(bundle_path),
                      "reloaded_bundle_scores_exactly_match": True,
                      "flat_control_reproduces_previous_metrics": flat_metrics == controls[seed]["metrics"]}
            write_json(child / "hierarchy_partition.json", report)
            completed.append({"split_seed": seed, "report_file": f"split-{seed}/hierarchy_partition.json",
                              "report_sha256": file_sha256(child / "hierarchy_partition.json"),
                              "flat_macro_f1": flat_metrics["macro_f1"],
                              "hierarchical_macro_f1": report["hierarchical_metrics"]["macro_f1"]})
            record_event(output, "hierarchy_partition_completed", **completed[-1])
            print(f"Completed split {seed}: flat={flat_metrics['macro_f1']}, hierarchy={report['hierarchical_metrics']['macro_f1']}", flush=True)
            del fit_frame, held_frame, binary_scores, type_scores, joint
        if hashes != {k: file_sha256(p) for k, p in inputs.items()}:
            raise ValueError("hierarchy inputs changed during execution")
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = {"schema": "servicerobot.diagnosis.hierarchy_report.v1", "plan": plan,
                  "completed_partitions": completed, "completed_fits": 6, "input_hashes_unchanged": True,
                  "completed_at_utc": datetime.now(timezone.utc).isoformat(), "diagnostic_only": True,
                  "official_validation_evaluated": False, "operating_model_evaluated": False,
                  "automatic_selection": False, "automatic_promotion": False,
                  "resources": {"elapsed_seconds": round(time.perf_counter() - started, 4),
                                "process_lifetime_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
                                "rss_source": "resource.getrusage_RUSAGE_SELF", "platform": sys.platform},
                  "limitations": ["reused_exploratory_holdouts_not_a_new_final_test", "rare_class_support_unchanged",
                                  "per_head_weighting_changes_class_priors_no_probability_calibration",
                                  "legacy_frozen_vocabulary_provenance_unchanged", "no_pooled_independent_score",
                                  "resource_timer_excludes_preflight_loading_and_feature_construction"]}
        write_json(output / "hierarchy_report.json", report)
        record_event(output, "hierarchy_run_completed", completed_fits=6)
    except Exception as error:
        record_event(output, "hierarchy_run_failed", error_type=type(error).__name__, detail=str(error))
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
    benchmark(args.data_dir, args.output, args.serving_dir, args.reference_report,
              rounds=args.rounds, data_kind=args.data_kind)


if __name__ == "__main__":
    main()
