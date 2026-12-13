"""Fixed-budget Training-only diagnostics; never select or promote a model."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from itertools import product
from numbers import Integral
from pathlib import Path
import platform
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn

from diagnosis_evaluation import (asset_error_analysis, asset_holdout, class_support_audit,
                                  class_weights, classification_metrics)
from diagnosis_features import FEATURE_POLICIES, apply_feature_policy, feature_policy_spec
from diagnosis_nominal import CONTEXT_ENCODINGS, context_encoding_spec, nominal_review
from pdm_runtime import FEATURE_BATCH_ROWS, make_feature_matrix_batched
from train_diagnosis import (DATA_KINDS, NORMAL_RATIOS, ROOT, WEIGHT_MODES, dataset_support,
                             file_sha256, load_dataset, record_event, training_rows,
                             validate_label_coverage, validate_metadata_contract)


def validate_output(data_dir: Path, output: Path, serving_dir: Path) -> None:
    absolute = output.absolute()
    if any(path.is_symlink() for path in (absolute, *absolute.parents)):
        raise ValueError("diagnostic output must not use symlinks")
    destination = output.resolve()
    for source in (data_dir.resolve(), serving_dir.resolve()):
        if destination == source or destination in source.parents or source in destination.parents:
            raise ValueError("diagnostic output must be separate from data and serving directories")
    if output.exists():
        raise ValueError("diagnostic output must be a new directory")


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def benchmark(data_dir: Path, output: Path, serving_dir: Path, *, rounds: int = 80,
              seed: int = 42, split_seed: int | None = None, data_kind: str = "unspecified",
              normal_ratios: tuple[int | None, ...] = NORMAL_RATIOS,
              weight_modes: tuple[str, ...] = WEIGHT_MODES,
              feature_policies: tuple[str, ...] = ("full",),
              context_encodings: tuple[str, ...] = ("numeric",)) -> dict:
    """Compare predeclared configurations even when diagnostic support is insufficient.

    The regular trainer's support, selection and promotion gates remain independent.
    Holdout labels are not used for early stopping or an automatic winner decision.
    """
    for name, value, minimum in (("rounds", rounds, 1), ("seed", seed, 0)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    rounds, seed = int(rounds), int(seed)
    split_seed = seed if split_seed is None else split_seed
    if (isinstance(split_seed, bool) or not isinstance(split_seed, Integral)
            or not 0 <= split_seed <= 2**32 - 64):
        raise ValueError("split_seed must allow 64 valid uint32 random states")
    split_seed = int(split_seed)
    if data_kind not in DATA_KINDS:
        raise ValueError("unknown data kind")
    if (not normal_ratios or any(r is not None and
            (isinstance(r, bool) or not isinstance(r, int) or r < 1) for r in normal_ratios)
            or len(set(normal_ratios)) != len(normal_ratios)):
        raise ValueError("normal ratios must be unique positive integers or None")
    if (not weight_modes or any(m not in WEIGHT_MODES for m in weight_modes)
            or len(set(weight_modes)) != len(weight_modes)):
        raise ValueError("weight modes must be unique supported values")
    if (not feature_policies or any(p not in FEATURE_POLICIES for p in feature_policies)
            or len(set(feature_policies)) != len(feature_policies) or "full" not in feature_policies):
        raise ValueError("feature policies need unique supported values and the full-feature reference")
    if (not context_encodings or any(e not in CONTEXT_ENCODINGS for e in context_encodings)
            or len(set(context_encodings)) != len(context_encodings) or "numeric" not in context_encodings):
        raise ValueError("context encodings require unique supported values and the numeric reference")
    if len(context_encodings) > 1 and feature_policies != ("full",):
        raise ValueError("paired nominal diagnostics must keep the full feature policy")
    if None not in normal_ratios or ("unweighted" not in weight_modes
                                    and len(feature_policies) == len(context_encodings) == 1):
        raise ValueError("diagnostics require an all-normal unweighted or paired full-feature reference")
    validate_output(data_dir, output, serving_dir)
    inputs = {"training_windows": data_dir / "enhanced_train.npz",
              "dataset_metadata": data_dir / "enhanced_meta.json",
              "serving_dataset_metadata": serving_dir / "enhanced_meta.json",
              "serving_model_metadata": serving_dir / "robot_pdm_enhanced_meta.json"}
    inputs.update({name: ROOT / "src" / name for name in
                   ("benchmark_diagnosis.py", "diagnosis_features.py", "diagnosis_nominal.py", "train_diagnosis.py",
                    "diagnosis_evaluation.py", "pdm_runtime.py")})
    hashes = {name: file_sha256(path) for name, path in inputs.items()}
    metadata, serving_dataset, serving_model = [json.loads(inputs[key].read_text(encoding="utf-8"))
        for key in ("dataset_metadata", "serving_dataset_metadata", "serving_model_metadata")]
    names = validate_metadata_contract(metadata, serving_dataset, serving_model)
    policies = {name: feature_policy_spec(metadata, name) for name in feature_policies}
    encodings = {name: context_encoding_spec(metadata, name) for name in context_encodings}
    train = load_dataset(inputs["training_windows"], with_features=False)
    validate_label_coverage(train["y"], names, "training")
    fit, holdout = asset_holdout(train["y"], train["groups"], split_seed, require_all_classes=True)
    support = class_support_audit(train["y"][holdout], train["groups"][holdout], names,
                                  min_rows_per_class=20, min_assets_per_class=2)
    split = {"protocol": "training_robot_group_holdout", "seed": split_seed,
             "training_seed": seed,
             "class_coverage_search": {"start_seed": split_seed, "max_attempts": 64,
                                       "criterion": "first_split_with_all_classes_on_both_sides",
                                       "model_scores_used": False},
             "fit_assets": sorted(set(train["groups"][fit])),
             "holdout_assets": sorted(set(train["groups"][holdout])),
             "fit_index_sha256": hashlib.sha256(fit.astype("<i8").tobytes()).hexdigest(),
             "holdout_index_sha256": hashlib.sha256(holdout.astype("<i8").tobytes()).hexdigest(),
             "fit_support": dataset_support(train["y"][fit], train["groups"][fit], names),
             "holdout_support": support}
    category_review = (nominal_review(train["S"], fit, holdout, metadata)
                       if "nominal_context" in encodings else None)
    features = pd.DataFrame(make_feature_matrix_batched(train.pop("X"), train.pop("S")))
    validate_output(data_dir, output, serving_dir)
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema": "servicerobot.diagnosis.diagnostic_benchmark.v1",
              "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "diagnostic_only": True, "official_validation_evaluated": False,
              "operating_model_evaluated": False, "automatic_selection": False,
              "promotion": {"eligible": False, "automatic_promotion": False,
                            "reasons": ["diagnostic_benchmark_not_a_release_evaluation"]},
              "data_kind": data_kind, "data_kind_source": "caller_declared",
              "lineage_sha256": hashes, "split": split,
              "environment": {"python": platform.python_version(), "numpy": np.__version__,
                              "pandas": pd.__version__, "lightgbm": lgb.__version__,
                              "scikit_learn": sklearn.__version__},
              "budget": {"rounds": rounds, "early_stopping": False, "fit_eval_set": False,
                         "normal_ratios": list(normal_ratios), "weight_modes": list(weight_modes),
                         "feature_policies": list(feature_policies),
                         "context_encodings": list(context_encodings),
                         "planned_fits": len(normal_ratios) * len(weight_modes) * len(policies) * len(encodings)},
              "feature_policies": policies,
              "context_encodings": encodings, "nominal_review": category_review,
              "feature_construction": {"n_features": 249, "dtype": "float32",
                                       "max_batch_rows": FEATURE_BATCH_ROWS},
              "limitations": ["holdout_scores_are_exploratory_not_official_validation",
                              "insufficient_support_is_reported_not_waived_for_release",
                              "overlapping_windows_are_not_independent_failure_events",
                              "frozen_legacy_encoding_may_include_historical_validation_vocabulary",
                              "no_metric_driven_seed_or_continuity_threshold_search"],
              "experiments": []}
    record_event(output, "diagnostic_run_started", **{k: v for k, v in report.items() if k != "experiments"})
    normal = names.index("정상")
    started = time.perf_counter()
    try:
        for (policy, spec), (encoding, encoding_spec) in product(policies.items(), encodings.items()):
            policy_features = pd.DataFrame(apply_feature_policy(features.to_numpy(copy=False), spec))
            for ratio in normal_ratios:
                indices = training_rows(train["y"], fit, normal, seed, ratio)
                fit_features, fit_labels = policy_features.iloc[indices], train["y"][indices]
                holdout_features = policy_features.iloc[holdout]
                for mode in weight_modes:
                    candidate_id = f"normal_{'all' if ratio is None else str(ratio) + 'x'}__{mode}"
                    if policy != "full":
                        candidate_id = f"{policy}__{candidate_id}"
                    if encoding != "numeric":
                        candidate_id = f"{encoding}__{candidate_id}"
                    record_event(output, "diagnostic_fit_started", candidate_id=candidate_id)
                    print(f"Fitting {candidate_id}: {len(indices)} rows, {rounds} rounds", flush=True)
                    fit_started = time.perf_counter()
                    model = lgb.LGBMClassifier(
                        n_estimators=rounds, learning_rate=0.05, num_leaves=63, max_depth=8,
                        min_child_samples=40, colsample_bytree=0.8, reg_lambda=1.0,
                        objective="multiclass", metric="None", random_state=seed, n_jobs=2,
                        verbosity=-1, deterministic=True, force_col_wise=True)
                    weights = class_weights(fit_labels, mode)
                    fit_arguments = ({"categorical_feature": encoding_spec["categorical_indices"]}
                                     if encoding_spec["categorical_indices"] else {})
                    model.fit(fit_features, fit_labels, sample_weight=weights, **fit_arguments)
                    probabilities = model.predict_proba(holdout_features)
                    metrics = classification_metrics(train["y"][holdout], probabilities, names)
                    metrics["asset_error_analysis"] = asset_error_analysis(
                        train["y"][holdout], probabilities.argmax(axis=1), train["groups"][holdout], names)
                    model_path = output / f"{candidate_id}.lgb.txt"
                    with model_path.open("x", encoding="utf-8") as stream:
                        stream.write(model.booster_.model_to_string())
                    row = {"candidate_id": candidate_id, "normal_ratio": ratio, "weight_mode": mode,
                           "feature_policy": spec, "context_encoding": encoding_spec,
                           "fit_arguments": fit_arguments, "fit_rows": len(indices),
                           "fit_support": dataset_support(fit_labels, train["groups"][indices], names),
                           "sample_weight": {"min": float(weights.min()), "max": float(weights.max()),
                                             "mean": float(weights.mean())},
                           "parameters": model.get_params(), "actual_iterations": model.booster_.current_iteration(),
                           "model_file": model_path.name, "model_sha256": file_sha256(model_path),
                           "holdout_metrics": metrics, "elapsed_sec": round(time.perf_counter() - fit_started, 4)}
                    write_json(output / f"{candidate_id}.json", row)
                    record_event(output, "diagnostic_fit_completed", **row)
                    report["experiments"].append(row)
                    print(f"Completed {candidate_id}: accuracy={metrics['accuracy']}, macro_f1={metrics['macro_f1']}",
                          flush=True)
                    del model, probabilities
                del fit_features, holdout_features
            del policy_features
        after = {name: file_sha256(path) for name, path in inputs.items()}
        if hashes != after:
            raise ValueError("diagnostic inputs changed during execution")
        report["input_hashes_unchanged"] = True
        report["elapsed_sec"] = round(time.perf_counter() - started, 4)
        report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "diagnostic_report.json", report)
        record_event(output, "diagnostic_run_completed", completed_fits=len(report["experiments"]),
                     elapsed_sec=report["elapsed_sec"])
    except Exception as error:
        record_event(output, "diagnostic_run_failed", error_type=type(error).__name__, detail=str(error))
        raise
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--serving-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--rounds", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, help="holdout search start; defaults to --seed")
    parser.add_argument("--data-kind", choices=DATA_KINDS, default="unspecified")
    parser.add_argument("--feature-policies", nargs="+", choices=FEATURE_POLICIES, default=["full"])
    parser.add_argument("--context-encodings", nargs="+", choices=CONTEXT_ENCODINGS, default=["numeric"])
    args = parser.parse_args()
    benchmark(args.data_dir, args.output, args.serving_dir, rounds=args.rounds,
              seed=args.seed, split_seed=args.split_seed, data_kind=args.data_kind,
              feature_policies=tuple(args.feature_policies), context_encodings=tuple(args.context_encodings))


if __name__ == "__main__":
    main()
