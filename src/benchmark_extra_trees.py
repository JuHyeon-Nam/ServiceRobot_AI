"""One fixed extra_trees toggle on two previously recorded Training-only robot splits."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import resource
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn

import audit_sensor_ranks as source
from audit_diagnosis_fit_runs import _hashes
from audit_robot_sensitivity import MODES as PRIOR_MODES, SOURCE, _read, load_inputs
from benchmark_centered import _fit, array_hash, spec_hash
from benchmark_diagnosis import validate_output, write_json
from benchmark_hierarchy import SPLIT_SEEDS, parameters
from benchmark_robot_weights import SCOPE
from diagnosis_evaluation import class_support_audit, class_weights
from diagnosis_features import feature_policy_spec
from pdm_runtime import make_feature_matrix_batched
from train_diagnosis import ROOT, file_sha256, load_dataset, record_event

CONTROL, CANDIDATE = "control", "extra_trees"
MODES = (CONTROL, CANDIDATE)
WEIGHT = "sqrt_balanced"


def configurations(rounds):
    control = lgb.LGBMClassifier(**parameters(rounds, "multiclass")).get_params()
    return {CONTROL: control, CANDIDATE: {**control, "extra_trees": True}}


def _partition(data, fit, old, names, prior_counts):
    y, groups = data["y"], data["groups"]
    held = np.flatnonzero(np.isin(groups, old["holdout_assets"]))
    weights = class_weights(y[fit], WEIGHT)
    weight_hash = array_hash(weights, "<f8")
    if (weight_hash != old["weight_sha256"][WEIGHT] or array_hash(fit) != old["fit_index_sha256"]
            or array_hash(y[fit]) != old["fit_labels_sha256"] or array_hash(held) != old["holdout_index_sha256"]
            or np.unique(groups[fit]).tolist() != old["fit_assets"]
            or np.unique(groups[held]).tolist() != old["holdout_assets"]
            or len(fit) != old["fit_rows"] or len(held) != old["holdout_rows"]
            or len(y) != len(fit) + len(held) or set(old["fit_assets"]) & set(old["holdout_assets"])):
        raise ValueError("Training memberships, labels or weights differ")
    for robot in old["holdout_assets"]:
        actual = np.bincount(y[held[groups[held] == robot]], minlength=len(names))
        if not np.array_equal(actual, prior_counts[robot].sum(axis=(1, 2))):
            raise ValueError("holdout class counts differ")
    part = {k: old[k] for k in ("split_seed", "fit_assets", "fit_rows", "fit_assets_sha256", "fit_index_sha256",
                                "fit_robot_codes_sha256", "fit_counts_sha256", "fit_labels_sha256",
                                "holdout_assets", "holdout_rows", "holdout_index_sha256",
                                "reference_model_sha256", "reference_flat_metrics_sha256")}
    support = class_support_audit(y[held], groups[held], names, min_rows_per_class=20, min_assets_per_class=2)
    return {**part, "sample_weight_sha256": weight_hash, "holdout_labels_sha256": array_hash(y[held]),
            "holdout_support": support}, (fit, held, weights)


def _prepare(data_dir):
    # Reuse both recorded audits: paired evidence binds the manifests; the descriptor
    # audit recomputes the fit roster, robot codes, class counts and ordered indices.
    paths, hashes, parent = source._inputs(data_dir)
    names, prior, digest = load_inputs(SOURCE)
    configs = configurations(80)
    spec = feature_policy_spec(_read(paths["dataset_metadata"], hashes["dataset_metadata"]), "full")
    if (digest != hashes["weight_plan"] or names != parent["class_order"] or parent["parameters"] != configs[CONTROL]
            or parent["feature_policy"] != spec or parent["feature_policy_sha256"] != spec_hash(spec)
            or parent["normal_ratio"] is not None or parent["context_encoding"] != "numeric"
            or parent["fit_eval_set"] or parent["early_stopping"] or parent["training_seed"] != 42):
        raise ValueError("reference policy or parameters differ")
    paths["reference_pairs"] = SOURCE / "paired_counts.json"
    for seed in SPLIT_SEEDS:
        folder = SOURCE / f"split-{seed}"
        paths[f"reference_partition_{seed}"] = folder / "weight_partition.json"
        for mode in PRIOR_MODES:
            paths[f"reference_{mode}_{seed}"] = folder / mode / "full.json"
    for script in ("audit_run_weight_pairs.py", "diagnosis_robot_sensitivity.py", "benchmark_extra_trees.py"):
        paths[script] = ROOT / "src" / script
    lineage = _hashes(paths)
    if any(lineage[k] != v for k, v in hashes.items()):
        raise ValueError("reference inputs changed")
    _, fit_ids, descriptors = source._prepare(paths, lineage, parent)
    data = load_dataset(paths["training_windows"], with_features=False)
    if not all(np.array_equal(data[k], v) for k, v in zip(("y", "groups"), descriptors)):
        raise ValueError("Training descriptors changed")
    del descriptors
    parts, indices = [], {}
    for old in parent["partitions"]:
        seed = old["split_seed"]
        part, indices[seed] = _partition(data, fit_ids[seed], old, names, prior[seed])
        parts.append(part)
    plan = {"schema": "servicerobot.diagnosis.extra_trees_plan.v1", **SCOPE,
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "lineage_sha256": lineage,
            "data_kind": parent["data_kind"], "reused_training_holdouts": True, "partitions": parts,
            "class_order": names, "parameters": configs, "training_seed": 42, "rounds": 80, "planned_fits": 4,
            "weight_mode": WEIGHT, "weight_source": "fit_labels_only", "normal_ratio": None,
            "feature_policy": spec, "feature_policy_sha256": spec_hash(spec), "context_encoding": "numeric",
            "fit_eval_set": False, "early_stopping": False, "parameter_search": False,
            "metrics": ["accuracy", "macro_f1", "per_class", "confusion_matrix", "normal_false_alarm_rate",
                        "fault_miss_rate", "per_robot_class_metrics", "paired_transitions", "exclude_one_robot"],
            "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                            "lightgbm": lgb.__version__, "scikit_learn": sklearn.__version__}}
    return plan, paths, data, indices


def check_native(params, mode, rounds, classes):
    expected = {"extra_trees": mode == CANDIDATE, "seed": 42, "num_threads": 2,
                "num_iterations": rounds, "objective": "multiclass", "num_class": classes}
    if (mode not in MODES or params.get("extra_trees") is not expected["extra_trees"]
            or any(params.get(k) != v for k, v in expected.items())):
        raise ValueError("native extra_trees or training budget mismatch")


def _compare(folder, plan, part, data, features, indices):
    names, configs = plan["class_order"], plan["parameters"]
    held = indices[1]
    if (configs != configurations(plan["rounds"]) or array_hash(held) != part["holdout_index_sha256"]
            or array_hash(data["y"][held]) != part["holdout_labels_sha256"]):
        raise ValueError("configuration or holdout changed")
    rows = {}
    for mode in MODES:
        sub = folder / mode
        sub.mkdir()
        print(f"configuration={mode}", flush=True)
        row = _fit(sub, features, data, names, part, indices, plan["feature_policy"], configs[mode])
        path = sub / "full.lgb.txt"
        if (row["parameters"] != configs[mode] or file_sha256(path) != row["model_sha256"]
                or row["actual_iterations"] != plan["rounds"] or not row["reloaded_scores_match"]):
            raise ValueError("fit did not match declared budget or restored artifact")
        native = lgb.Booster(model_file=str(path)).params
        check_native(native, mode, plan["rounds"], len(names))
        rows[mode] = {**row, "native_parameters": native}
    control = rows[CONTROL]
    if rows[CANDIDATE]["native_parameters"] != {**control["native_parameters"], "extra_trees": True}:
        raise ValueError("additional native parameter changed")
    path = folder / "tree_partition.json"
    write_json(path, {"split_seed": part["split_seed"], "experiments": rows})
    return {"split_seed": part["split_seed"], "report_file": path.relative_to(folder.parent).as_posix(),
            "report_sha256": file_sha256(path), "native_only_toggle": True,
            "control_model_reproduced": control["model_sha256"] == part["reference_model_sha256"],
            "control_metrics_reproduced": spec_hash(control["holdout_metrics"]) == part["reference_flat_metrics_sha256"],
            "macro_f1": {mode: row["holdout_metrics"]["macro_f1"] for mode, row in rows.items()}}


def benchmark(data_dir: Path, output: Path):
    start = time.perf_counter()
    for directory in (data_dir, SOURCE, source.RUNS):
        validate_output(directory, output, source.SERVING)
    plan, paths, data, indices = _prepare(data_dir)
    validate_output(data_dir, output, source.SERVING)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "run_plan.json"
    write_json(path, plan)
    digest = file_sha256(path)
    record_event(output, "run_started", plan_sha256=digest, planned_fits=plan["planned_fits"])

    def verify():
        if _read(path, digest) != plan or _hashes(paths) != plan["lineage_sha256"]:
            raise ValueError("plan or inputs changed")

    completed = []
    try:
        verify()
        features = make_feature_matrix_batched(data.pop("X"), data.pop("S"))
        features.flags.writeable = False
        loop = time.perf_counter()
        for part in plan["partitions"]:
            verify()
            seed = part["split_seed"]
            folder = output / f"split-{seed}"
            folder.mkdir()
            item = _compare(folder, plan, part, data, features, indices[seed])
            completed.append(item)
            record_event(output, "partition_completed", **item)
            print(f"Completed {seed}: {item['macro_f1']}", flush=True)
        verify()
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = {"schema": "servicerobot.diagnosis.extra_trees_report.v1", **SCOPE, "plan_sha256": digest,
                  "completed_at_utc": datetime.now(timezone.utc).isoformat(), "input_hashes_unchanged": True,
                  "completed_fits": 2 * len(completed), "completed_partitions": completed,
                  "resources": {"loop_seconds": round(time.perf_counter() - loop, 4),
                                "elapsed_seconds": round(time.perf_counter() - start, 4),
                                "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
                                "platform": sys.platform},
                  "limitations": ["reused_training_holdouts_not_independent_or_pooled",
                                  "insufficient_rare_class_support", "legacy_frozen_vocabulary"]}
        write_json(output / "tree_report.json", report)
        record_event(output, "run_completed", report_sha256=file_sha256(output / "tree_report.json"))
        return report
    except Exception as error:
        record_event(output, "run_failed", error_type=type(error).__name__, detail=str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    benchmark(**vars(parser.parse_args()))
