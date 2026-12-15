"""One fixed Training-only comparison: full vs within-window centered history."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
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
from benchmark_hierarchy import SPLIT_SEEDS, metrics_with_assets, parameters
from diagnosis_evaluation import (_classification_evidence, asset_holdout, class_support_audit,
                                  class_weights)
from diagnosis_features import CENTERED_HISTORY, apply_feature_policy, feature_policy_spec
from diagnosis_hierarchy import hierarchy_spec
from pdm_runtime import FEATURE_BATCH_ROWS, make_feature_matrix_batched
from train_diagnosis import (ROOT, file_sha256, load_dataset, record_event, validate_label_coverage,
                             validate_metadata_contract)

POLICIES = ("full", CENTERED_HISTORY)
DATA_KINDS = ("synthetic_fixture", "aihub_recorded")


def spec_hash(spec):
    payload = json.dumps(spec, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def array_hash(values, dtype="<i8"):
    return hashlib.sha256(values.astype(dtype, copy=False).tobytes()).hexdigest()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _partition(data, names, seed):
    y, groups = data["y"], data["groups"]
    fit, held = asset_holdout(y, groups, seed, require_all_classes=True)
    weights = class_weights(y[fit], "sqrt_balanced")
    part = {"split_seed": seed, "fit_assets": sorted(set(groups[fit])),
            "holdout_assets": sorted(set(groups[held])), "fit_rows": len(fit), "holdout_rows": len(held),
            "fit_index_sha256": array_hash(fit), "holdout_index_sha256": array_hash(held),
            "holdout_support": class_support_audit(y[held], groups[held], names,
                                                   min_rows_per_class=20, min_assets_per_class=2)}
    return part, (fit, held, weights)


def _reference(inputs, hashes, names, data, rounds, kind):
    report = _read(inputs["reference_report"])
    plan = report.get("plan", {})
    results = report.get("completed_partitions", [])
    contract = hierarchy_spec(names)
    if (report.get("schema") != "servicerobot.diagnosis.hierarchy_report.v1"
            or report.get("diagnostic_only") is not True or report.get("completed_fits") != 6
            or report.get("input_hashes_unchanged") is not True
            or any(report.get(k) is not False for k in ("official_validation_evaluated", "operating_model_evaluated",
                                                         "automatic_selection", "automatic_promotion"))
            or plan.get("contract") != contract or plan.get("data_kind") != kind
            or plan.get("rounds") != rounds or plan.get("training_seed") != 42
            or plan.get("normal_ratio", "missing") is not None or plan.get("weight_mode") != "sqrt_balanced_per_head"
            or plan.get("early_stopping") is not False or plan.get("fit_eval_set") is not False
            or any(plan.get("lineage_sha256", {}).get(k) != hashes[k] for k in
                   ("training_windows", "dataset_metadata", "serving_dataset_metadata", "serving_model_metadata"))
            or [p.get("split_seed") for p in results] != list(SPLIT_SEEDS)
            or len(plan.get("partitions", [])) != 2):
        raise ValueError("expected the complete matching Training-only hierarchy reference")
    controls, indices, parts = {}, {}, []
    params = lgb.LGBMClassifier(**parameters(rounds, "multiclass")).get_params()
    for item, planned in zip(results, plan["partitions"]):
        seed = item["split_seed"]
        relative = f"split-{seed}/hierarchy_partition.json"
        path = inputs["reference_report"].parent / relative
        if item.get("report_file") != relative or path.is_symlink() or path.parent.is_symlink():
            raise ValueError("invalid hierarchy partition path")
        key = f"reference_split_{seed}"
        inputs[key] = path
        hashes[key] = file_sha256(path)
        if hashes[key] != item.get("report_sha256"):
            raise ValueError("hierarchy partition hash mismatch")
        child = _read(path)
        split, indices[seed] = _partition(data, names, seed)
        fit, held, weights = indices[seed]
        metrics = child.get("flat_metrics")
        evidence, errors = _classification_evidence(metrics)
        flat = [m for m in child.get("models", []) if m.get("role") == "flat"]
        labels_digest = array_hash(data["y"][fit])
        weights_digest = array_hash(weights, "<f8")
        if (child.get("schema") != "servicerobot.diagnosis.hierarchy_partition.v1"
                or child.get("contract") != contract or planned != split or child.get("split") != split
                or errors or evidence["class_order"] != tuple(names) or metrics["macro_f1"] != item.get("flat_macro_f1")
                or evidence["support"] != tuple(np.bincount(data["y"][held]))
                or len(flat) != 1 or flat[0].get("parameters") != params or flat[0].get("class_order") != names
                or flat[0].get("fit_index_sha256") != split["fit_index_sha256"]
                or flat[0].get("fit_labels_sha256") != labels_digest or flat[0].get("fit_rows") != len(fit)
                or flat[0].get("sample_weight", {}).get("mode") != "sqrt_balanced"
                or flat[0]["sample_weight"].get("sha256") != weights_digest):
            raise ValueError("flat reference metrics, parameters, indices, labels or weights differ")
        parts.append({**split, "fit_labels_sha256": labels_digest, "sample_weight_sha256": weights_digest,
                      "reference_flat_metrics_sha256": spec_hash(metrics)})
        controls[seed] = metrics
    return parts, indices, controls, params


def policy_frame(features, indices, spec):
    # Gather directly into the one frame used by LightGBM, not a second full dataset.
    values = np.empty((len(indices), 249), dtype=np.float32)
    for start in range(0, len(indices), FEATURE_BATCH_ROWS):
        rows = indices[start:start + FEATURE_BATCH_ROWS]
        values[start:start + len(rows)] = apply_feature_policy(features[rows], spec)
    return pd.DataFrame(values, index=indices, copy=False)


def robot_scores(metrics):
    """Keep unavailable rates null; no robot macro averages over unsupported classes."""
    result = {}
    for robot, summary in metrics["asset_error_analysis"]["per_asset"].items():
        matrix = np.asarray(summary["confusion_matrix"])
        actual, predicted = matrix.sum(1), matrix.sum(0)
        rows = {}
        for i, name in enumerate(metrics["class_order"]):
            tp, n, m = int(matrix[i, i]), int(actual[i]), int(predicted[i])
            rows[name] = {"support": n, "predicted": m, "precision": tp / m if m else None,
                          "recall": tp / n if n else None, "f1-score": 2 * tp / (n + m) if n + m else None}
        result[robot] = rows
    return result


def _fit(folder, features, data, names, partition, indices, spec, params):
    fit, held, weights = indices
    policy = spec["policy"]
    record_event(folder, "fit_started", policy=policy, feature_policy_sha256=spec_hash(spec))
    print(f"split={partition['split_seed']} policy={policy} fit={len(fit)} holdout={len(held)}", flush=True)
    frame = policy_frame(features, fit, spec)
    labels = data["y"][fit]
    fingerprints = {"fit_index_sha256": array_hash(frame.index.to_numpy()),
                    "fit_labels_sha256": array_hash(labels), "sample_weight_sha256": array_hash(weights, "<f8")}
    if any(partition[key] != value for key, value in fingerprints.items()):
        raise ValueError("fit data changed after preflight")
    model = lgb.LGBMClassifier(**params)
    model.fit(frame, labels, sample_weight=weights)
    del frame
    if not np.array_equal(model.classes_, np.arange(len(names))):
        raise ValueError("unexpected trained class order")
    path = folder / f"{policy}.lgb.txt"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(model.booster_.model_to_string())
    info = {"model_file": path.name, "model_sha256": file_sha256(path),
            "actual_iterations": model.booster_.current_iteration(), "parameters": model.get_params(),
            "class_order": names, "feature_policy": spec, "feature_policy_sha256": spec_hash(spec),
            "diagnostic_only": True, "automatic_promotion": False, **fingerprints}
    manifest = folder / f"{policy}.json"
    write_json(manifest, info)
    frame = policy_frame(features, held, spec)
    scores = model.predict_proba(frame)
    del model, frame
    saved = _read(manifest)
    if saved != info or file_sha256(path) != saved["model_sha256"]:
        raise ValueError("candidate model or policy changed before reload")
    restored = lgb.Booster(model_file=str(path))
    if (restored.num_feature() != 249 or restored.num_model_per_iteration() != len(names)
            or restored.current_iteration() != info["actual_iterations"]
            or not 1 <= restored.current_iteration() <= params["n_estimators"]):
        raise ValueError("unexpected native model shape or iterations")
    replay = restored.predict(policy_frame(features, held, saved["feature_policy"]), num_threads=2)
    if not np.array_equal(scores, replay):
        raise ValueError("restored holdout scores differ")
    metrics = metrics_with_assets(data["y"][held], scores, data["groups"][held], names)
    record_event(folder, "fit_completed", policy=policy, model_sha256=info["model_sha256"],
                 macro_f1=metrics["macro_f1"], actual_iterations=info["actual_iterations"])
    return {**info, "manifest_sha256": file_sha256(manifest), "reloaded_scores_match": True,
            "holdout_metrics": metrics, "per_robot_class_metrics": robot_scores(metrics)}


def benchmark(data_dir: Path, output: Path, serving_dir: Path, reference_report: Path, *,
              data_kind: str, rounds: int = 80):
    if (data_kind not in DATA_KINDS or type(rounds) is not int or not 1 <= rounds <= 80
            or (data_kind == "aihub_recorded" and rounds != 80)):
        raise ValueError("invalid centered benchmark budget or data kind")
    validate_output(data_dir, output, serving_dir)
    inputs = {"training_windows": data_dir / "enhanced_train.npz", "dataset_metadata": data_dir / "enhanced_meta.json",
              "reference_report": reference_report, "serving_dataset_metadata": serving_dir / "enhanced_meta.json",
              "serving_model_metadata": serving_dir / "robot_pdm_enhanced_meta.json"}
    inputs.update({name: ROOT / "src" / name for name in (
        "benchmark_centered.py", "benchmark_hierarchy.py", "benchmark_diagnosis.py", "diagnosis_features.py",
        "diagnosis_hierarchy.py", "diagnosis_evaluation.py", "train_diagnosis.py", "pdm_runtime.py")})
    hashes = {k: file_sha256(p) for k, p in inputs.items()}
    metadata = _read(inputs["dataset_metadata"])
    names = validate_metadata_contract(metadata, _read(inputs["serving_dataset_metadata"]),
                                       _read(inputs["serving_model_metadata"]))
    if len(names) != 9 or metadata.get("window_contract") != {
            "history": "30 observations before target", "context": "at target time"}:
        raise ValueError("expected nine classes and the original history/target contract")
    policies = {key: feature_policy_spec(metadata, key) for key in POLICIES}
    data = load_dataset(inputs["training_windows"], with_features=False)
    validate_label_coverage(data["y"], names, "training")
    parts, indices, controls, params = _reference(inputs, hashes, names, data, rounds, data_kind)
    plan = {"schema": "servicerobot.diagnosis.centered_plan.v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "lineage_sha256": hashes, "data_kind": data_kind, "data_kind_source": "caller_declared",
            "partitions": parts, "planned_fits": 4, "training_seed": 42, "rounds": rounds, "parameters": params,
            "feature_policies": policies, "feature_policy_sha256": {k: spec_hash(v) for k, v in policies.items()},
            "normal_ratio": None, "weight_mode": "sqrt_balanced", "weight_source": "fit_labels_only",
            "feature_batch_rows": FEATURE_BATCH_ROWS, "context_encoding": "numeric",
            "early_stopping": False, "fit_eval_set": False, "policy_or_seed_search": False,
            "window_or_label_changed": False, "reused_training_holdouts": True,
            "automatic_selection": False, "automatic_promotion": False,
            "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                            "lightgbm": lgb.__version__, "scikit_learn": sklearn.__version__}}
    validate_output(data_dir, output, serving_dir)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run_plan.json", plan)
    record_event(output, "run_started", plan_sha256=file_sha256(output / "run_plan.json"))
    completed = []
    try:
        features = make_feature_matrix_batched(data.pop("X"), data.pop("S"))
        features.flags.writeable = False
        started = time.perf_counter()
        for part in parts:
            if hashes != {k: file_sha256(p) for k, p in inputs.items()}:
                raise ValueError("inputs changed before fitting")
            seed = part["split_seed"]
            folder = output / f"split-{seed}"
            folder.mkdir()
            rows = [_fit(folder, features, data, names, part, indices[seed], spec, params)
                    for spec in policies.values()]
            path = folder / "centered_partition.json"
            write_json(path, {"split": part, "experiments": rows})
            completed.append({"split_seed": seed, "report_file": str(path.relative_to(output).as_posix()),
                              "report_sha256": file_sha256(path),
                              "flat_metrics_reproduced": rows[0]["holdout_metrics"] == controls[seed],
                              "macro_f1": {r["feature_policy"]["policy"]: r["holdout_metrics"]["macro_f1"]
                                           for r in rows}})
            record_event(output, "partition_completed", **completed[-1])
            print(f"Completed {seed}: {completed[-1]['macro_f1']}", flush=True)
        if hashes != {k: file_sha256(p) for k, p in inputs.items()} or _read(output / "run_plan.json") != plan:
            raise ValueError("inputs or plan changed during execution")
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = {"schema": "servicerobot.diagnosis.centered_report.v1", "plan": plan,
                  "completed_at_utc": datetime.now(timezone.utc).isoformat(), "completed_partitions": completed,
                  "completed_fits": 4, "input_hashes_unchanged": True, "diagnostic_only": True,
                  "official_validation_evaluated": False, "operating_model_evaluated": False,
                  "automatic_selection": False, "automatic_promotion": False,
                  "resources": {"loop_seconds": round(time.perf_counter() - started, 4),
                                "process_lifetime_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
                                "rss_source": "resource.getrusage_RUSAGE_SELF", "platform": sys.platform},
                  "limitations": ["reused_training_holdouts_not_independent_or_pooled", "rare_class_support_unchanged",
                                  "legacy_frozen_encoding_may_include_historical_validation_vocabulary",
                                  "absolute_levels_retained_not_identity_removal_or_exact_float_inversion",
                                  "not_calibrated_fault_probabilities", "same_policy_required_for_inference",
                                  "loop_excludes_preflight_loading_and_base_feature_construction"]}
        write_json(output / "centered_report.json", report)
        record_event(output, "run_completed", completed_fits=4)
        return report
    except Exception as error:
        record_event(output, "run_failed", error_type=type(error).__name__, detail=str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--serving-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--data-kind", choices=DATA_KINDS, required=True)
    benchmark(**vars(parser.parse_args()))
