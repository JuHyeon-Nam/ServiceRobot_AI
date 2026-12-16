"""Fixed Training-only fit-weight comparison against the recorded full controls."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import resource
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn

from benchmark_centered import DATA_KINDS, _fit, _partition, _read, array_hash, robot_scores, spec_hash
from benchmark_diagnosis import validate_output, write_json
from benchmark_hierarchy import SPLIT_SEEDS, parameters
from diagnosis_evaluation import _classification_evidence
from diagnosis_features import feature_policy_spec
from diagnosis_robot_weights import ADJUSTED, BASE, fit_robot_weights, policy_specs
from pdm_runtime import make_feature_matrix_batched
from train_diagnosis import (ROOT, file_sha256, load_dataset, record_event, validate_label_coverage,
                             validate_metadata_contract)

# Pin the complete recorded parent; it binds both partition reports and input hashes.
RECORDED_PARENT = "53b1648d22431a29d0d397f86dad55937e8950b51760826a81260c4e077e66dc"
SCOPE = {"diagnostic_only": True, "official_validation_evaluated": False, "operating_model_evaluated": False,
         "automatic_selection": False, "automatic_promotion": False}


def _inputs(data_dir, serving_dir, reference_report):
    paths = {"training_windows": data_dir / "enhanced_train.npz", "dataset_metadata": data_dir / "enhanced_meta.json",
             "serving_dataset_metadata": serving_dir / "enhanced_meta.json",
             "serving_model_metadata": serving_dir / "robot_pdm_enhanced_meta.json",
             "reference_report": reference_report, "reference_plan": reference_report.parent / "run_plan.json"}
    for seed in SPLIT_SEEDS:
        folder = reference_report.parent / f"split-{seed}"
        paths[f"reference_split_{seed}"] = folder / "centered_partition.json"
        paths[f"reference_manifest_{seed}"] = folder / "full.json"
    for name in ("benchmark_robot_weights", "diagnosis_robot_weights", "benchmark_centered", "benchmark_diagnosis",
                 "benchmark_hierarchy", "diagnosis_evaluation", "diagnosis_features", "train_diagnosis", "pdm_runtime"):
        paths[name + ".py"] = ROOT / "src" / (name + ".py")
    return paths


def _hashes(paths):
    if any(path.is_symlink() or path.parent.is_symlink() for path in paths.values()):
        raise ValueError("expected regular input files")
    return {key: file_sha256(path) for key, path in paths.items()}


def _reference(paths, hashes, settings, spec):
    parent = _read(paths["reference_report"])
    plan = _read(paths["reference_plan"])
    results = parent["completed_partitions"]
    if (settings["data_kind"] == "aihub_recorded" and hashes["reference_report"] != RECORDED_PARENT):
        raise ValueError("unexpected recorded reference digest")
    if (parent.get("schema") != "servicerobot.diagnosis.centered_report.v1" or parent.get("plan") != plan
            or parent.get("completed_fits") != 4 or parent.get("input_hashes_unchanged") is not True
            or any(parent.get(k) is not v for k, v in SCOPE.items())
            or plan.get("weight_mode") != BASE or plan.get("weight_source") != "fit_labels_only"
            or any(k not in plan or plan[k] != v for k, v in settings.items())
            or plan["feature_policies"]["full"] != spec or plan["feature_policy_sha256"]["full"] != spec_hash(spec)
            or [r["split_seed"] for r in results] != list(SPLIT_SEEDS)
            or [p["split_seed"] for p in plan["partitions"]] != list(SPLIT_SEEDS)
            or any(plan["lineage_sha256"].get(k) != hashes[k] for k in
                   ("training_windows", "dataset_metadata", "serving_dataset_metadata", "serving_model_metadata"))):
        raise ValueError("incompatible Training reference, metadata or settings")
    return zip(plan["partitions"], results)


def _prepare_split(paths, hashes, planned, item, names, data, settings, spec):
    seed = item["split_seed"]
    key = f"reference_split_{seed}"
    if (item["report_file"] != f"split-{seed}/centered_partition.json" or item["report_sha256"] != hashes[key]
            or item["flat_metrics_reproduced"] is not True):
        raise ValueError("invalid full reference partition")
    child = _read(paths[key])
    full = child["experiments"][0]
    metrics = full["holdout_metrics"]
    manifest = _read(paths[f"reference_manifest_{seed}"])
    part, (fit, held, original) = _partition(data, names, seed)
    y, groups = data["y"][fit], data["groups"][fit]
    evidence, errors = _classification_evidence(metrics)
    part.update(fit_labels_sha256=array_hash(y), sample_weight_sha256=array_hash(original, "<f8"),
                reference_flat_metrics_sha256=spec_hash(metrics))
    if (child["split"] != part or planned != part or errors or evidence["class_order"] != tuple(names)
            or evidence["support"] != tuple(np.bincount(data["y"][held]))
            or item["macro_f1"]["full"] != metrics["macro_f1"] or robot_scores(metrics) != full["per_robot_class_metrics"]
            or full["manifest_sha256"] != hashes[f"reference_manifest_{seed}"]
            or any(full.get(k) != v for k, v in manifest.items()) or full["class_order"] != names
            or full["feature_policy"] != spec or full["feature_policy_sha256"] != spec_hash(spec)
            or full["parameters"] != settings["parameters"] or full["reloaded_scores_match"] is not True
            or any(part[k] != full[k] for k in ("fit_index_sha256", "fit_labels_sha256", "sample_weight_sha256"))):
        raise ValueError("full reference metrics, policy, model, indices, labels or weights differ")

    weights, contributions = fit_robot_weights(y, groups, names)
    if not np.array_equal(original, weights[BASE]):
        raise ValueError("fit baseline differs from verified weights")
    return {**part, "reference_model_sha256": full["model_sha256"],
            "weight_sha256": {k: array_hash(w, "<f8") for k, w in weights.items()},
            "fit_contributions": contributions,
            "changed": not np.array_equal(weights[BASE], weights[ADJUSTED])}, (fit, held, weights)


def _compare(folder, part, indices, plan, features, data, names):
    fit, held, weights = indices
    if array_hash(held) != part["holdout_index_sha256"]:
        raise ValueError("holdout changed after preflight")
    rows = {}
    for mode in (BASE, ADJUSTED):
        sub = folder / mode
        sub.mkdir()
        # The native fitting helper binds the actual sample vector and reloads all holdout scores.
        fit_spec = {**part, "sample_weight_sha256": part["weight_sha256"][mode]}
        print(f"weight_policy={mode}", flush=True)
        row = _fit(sub, features, data, names, fit_spec, (fit, held, weights[mode]),
                   plan["feature_policy"], plan["parameters"])
        row["weight_policy_sha256"] = plan["weight_policy_sha256"][mode]
        rows[mode] = row
    path = folder / "weight_partition.json"
    write_json(path, {"split": part, "experiments": rows})
    full = rows[BASE]
    return {"split_seed": part["split_seed"], "report_file": path.relative_to(folder.parent).as_posix(),
            "report_sha256": file_sha256(path),
            "full_metrics_reproduced": spec_hash(full["holdout_metrics"]) == part["reference_flat_metrics_sha256"],
            "full_model_reproduced": full["model_sha256"] == part["reference_model_sha256"],
            "macro_f1": {k: row["holdout_metrics"]["macro_f1"] for k, row in rows.items()}}


def benchmark(data_dir: Path, output: Path, serving_dir: Path, reference_report: Path, *,
              data_kind: str, rounds: int = 80):
    if (data_kind not in DATA_KINDS or type(rounds) is not int or not 1 <= rounds <= 80
            or (data_kind == "aihub_recorded" and rounds != 80)):
        raise ValueError("invalid fit budget or data kind")
    validate_output(data_dir, output, serving_dir)
    validate_output(reference_report.parent, output, ROOT / "data/processed")
    inputs = _inputs(data_dir, serving_dir, reference_report)
    hashes = _hashes(inputs)
    metadata = _read(inputs["dataset_metadata"])
    names = validate_metadata_contract(metadata, _read(inputs["serving_dataset_metadata"]),
                                       _read(inputs["serving_model_metadata"]))
    if len(names) != 9 or metadata.get("window_contract") != {
            "history": "30 observations before target", "context": "at target time"}:
        raise ValueError("expected original nine classes and past history contract")
    spec = feature_policy_spec(metadata, "full")
    settings = {"data_kind": data_kind, "rounds": rounds, "training_seed": 42,
                "parameters": lgb.LGBMClassifier(**parameters(rounds, "multiclass")).get_params(),
                "normal_ratio": None, "early_stopping": False, "fit_eval_set": False, "context_encoding": "numeric",
                "window_or_label_changed": False, "policy_or_seed_search": False, "reused_training_holdouts": True}
    reference = _reference(inputs, hashes, settings, spec)
    data = load_dataset(inputs["training_windows"], with_features=False)
    validate_label_coverage(data["y"], names, "training")
    parts, indices = [], {}
    for planned, item in reference:
        part, indices[item["split_seed"]] = _prepare_split(inputs, hashes, planned, item, names, data, settings, spec)
        parts.append(part)

    specs = policy_specs()
    plan = {"schema": "servicerobot.diagnosis.robot_weights_plan.v1", **settings, **SCOPE,
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "lineage_sha256": hashes,
            "feature_policy": spec, "feature_policy_sha256": spec_hash(spec), "weight_policies": specs,
            "weight_policy_sha256": {k: spec_hash(v) for k, v in specs.items()},
            "partitions": parts, "planned_fits": 2 * sum(p["changed"] for p in parts),
            "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                            "lightgbm": lgb.__version__, "scikit_learn": sklearn.__version__}}
    validate_output(data_dir, output, serving_dir)
    output.mkdir(parents=True, exist_ok=False)
    plan_path = output / "run_plan.json"
    write_json(plan_path, plan)
    plan_digest = file_sha256(plan_path)
    record_event(output, "run_started", plan_sha256=plan_digest, planned_fits=plan["planned_fits"])

    def verify():
        if hashes != _hashes(inputs) or file_sha256(plan_path) != plan_digest or plan != _read(plan_path):
            raise ValueError("inputs or predeclared plan changed")

    completed = []
    try:
        if plan["planned_fits"]:
            features = make_feature_matrix_batched(data.pop("X"), data.pop("S"))
            features.flags.writeable = False
        started = time.perf_counter()
        for part in parts:
            seed = part["split_seed"]
            if not part["changed"]:
                record_event(output, "skipped_identical_weights", split_seed=seed)
                continue
            verify()
            folder = output / f"split-{seed}"
            folder.mkdir()
            result = _compare(folder, part, indices[seed], plan, features, data, names)
            completed.append(result)
            record_event(output, "partition_completed", **result)
            print(f"Completed {seed}: {result['macro_f1']}", flush=True)
        verify()
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = {"schema": "servicerobot.diagnosis.robot_weights_report.v1", "plan": plan, **SCOPE,
                  "completed_at_utc": datetime.now(timezone.utc).isoformat(), "input_hashes_unchanged": True,
                  "completed_fits": 2 * len(completed), "completed_partitions": completed,
                  "resources": {"loop_seconds": round(time.perf_counter() - started, 4),
                                "process_lifetime_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
                                "rss_source": "resource.getrusage_RUSAGE_SELF", "platform": sys.platform},
                  "limitations": ["reused_training_holdouts_not_independent_or_pooled", "no_new_independent_assets",
                                  "legacy_frozen_encoding_may_include_historical_validation_vocabulary",
                                  "weight_mass_not_feature_importance", "clip_precedes_normalization",
                                  "loop_excludes_preflight_loading_and_base_feature_construction"]}
        write_json(output / "weight_report.json", report)
        record_event(output, "run_completed", completed_fits=report["completed_fits"])
        return report
    except Exception as error:
        record_event(output, "run_failed", error_type=type(error).__name__, detail=str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--serving-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--data-kind", choices=DATA_KINDS, required=True)
    benchmark(**vars(parser.parse_args()))
