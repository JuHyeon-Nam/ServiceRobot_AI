"""Compare one run-length correction to fresh controls on two frozen Training splits."""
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

import audit_diagnosis_fit_runs as audit
from audit_diagnosis_temporal import load_descriptors
from benchmark_centered import _fit, _read, array_hash, robot_scores, spec_hash
from benchmark_diagnosis import validate_output, write_json
from benchmark_hierarchy import SPLIT_SEEDS, parameters
from benchmark_robot_weights import SCOPE
from diagnosis_evaluation import _classification_evidence
from diagnosis_features import feature_policy_spec
from diagnosis_run_weights import ADJUSTED, BASE, POLICY, fit_run_weights
from pdm_runtime import make_feature_matrix_batched
from train_diagnosis import ROOT, file_sha256, load_dataset, record_event, validate_metadata_contract

AUDIT_SHA256 = "7b39b8076e09e82e90a51c0d0507aba5eec53fac47076a117aad3f5d3a2579e8"
REPORTS = ROOT / "docs/experiments"
REFERENCE = REPORTS / "diagnosis-robot-weights-20261216"
AUDIT = REPORTS / "diagnosis-fit-runs-20261217"


def _inputs(data_dir):
    paths = audit._inputs(data_dir, REFERENCE / "weight_report.json")
    paths.update(audit_report=AUDIT / "fit_runs_report.json", audit_plan=AUDIT / "run_plan.json")
    for seed in SPLIT_SEEDS:
        paths[f"audit_split_{seed}"] = AUDIT / f"split-{seed}.json"
        paths[f"manifest_{seed}"] = REFERENCE / f"split-{seed}" / BASE / "full.json"
    for name in ("diagnosis_evaluation", "diagnosis_features", "pdm_runtime", "benchmark_robot_weights",
                 "diagnosis_robot_weights", "benchmark_run_weights", "diagnosis_run_weights"):
        paths[name + ".py"] = ROOT / "src" / (name + ".py")
    return paths


def _parents(paths, hashes, names, feature, params):
    prior = audit._reference(paths, hashes)
    report, plan = _read(paths["audit_report"]), _read(paths["audit_plan"])
    if (hashes["audit_report"] != AUDIT_SHA256
            or report["plan_sha256"] != hashes["audit_plan"] or not report["input_hashes_unchanged"]
            or plan["class_order"] != names or plan["rule"] != audit.RULE
            or plan["rule_sha256"] != spec_hash(audit.RULE)
            or any(hashes[k] != v for k, v in plan["lineage_sha256"].items())
            or any(hashes[k] != v for k, v in prior["lineage_sha256"].items() if k.endswith(".py"))
            or prior["parameters"] != params or prior["feature_policy"] != feature
            or prior["feature_policy_sha256"] != spec_hash(feature)):
        raise ValueError("audit, input, code or baseline contract mismatch")
    for part, result in zip(prior["partitions"], report["completed_partitions"], strict=True):
        seed = part["split_seed"]
        full = _read(paths[f"reference_split_{seed}"])["experiments"][BASE]
        manifest = f"manifest_{seed}"
        metrics = full["holdout_metrics"]
        evidence, errors = _classification_evidence(metrics)
        if (result["split_seed"] != seed or result["report_file"] != f"split-{seed}.json"
                or result["report_sha256"] != hashes[f"audit_split_{seed}"]
                or full["manifest_sha256"] != hashes[manifest]
                or any(full[k] != v for k, v in _read(paths[manifest]).items())
                or full["parameters"] != params or full["feature_policy"] != feature
                or full["class_order"] != names or not full["reloaded_scores_match"]
                or full["weight_policy_sha256"] != spec_hash(prior["weight_policies"][BASE])
                or full["model_sha256"] != part["reference_model_sha256"]
                or any(full[k] != part[k] for k in ("fit_index_sha256", "fit_labels_sha256", "sample_weight_sha256"))
                or errors or evidence["class_order"] != tuple(names)
                or spec_hash(metrics) != part["reference_flat_metrics_sha256"]
                or robot_scores(metrics) != full["per_robot_class_metrics"]):
            raise ValueError("reference metrics, manifest or split mismatch")
    return prior, plan


def _prepare_split(rows, old, expected, distribution, names):
    fit, info = audit.verify_fit(rows, old, names)
    if info != expected or distribution["split_seed"] != info["split_seed"]:
        raise ValueError("fit roster, codes or counts mismatch")
    held = np.flatnonzero(np.isin(rows["groups"], old["holdout_assets"]))
    weights, table = fit_run_weights(rows["y"][fit], rows["groups"][fit], rows["target_times"][fit], names)
    digests = {mode: array_hash(w, "<f8") for mode, w in weights.items()}
    if (digests[BASE] != old["sample_weight_sha256"] or digests[BASE] != old["weight_sha256"][BASE]
            or array_hash(held) != old["holdout_index_sha256"]):
        raise ValueError("control weights or holdout membership changed")
    recorded = {(robot, name): cell["length_counts"] for robot, item in distribution["by_robot"].items()
                for name, cell in item["by_class"].items()}
    calculated = {(robot, name): cell["length_counts"] for name, item in table.items()
                  for robot, cell in item["per_robot"].items()}
    if recorded != calculated:
        raise ValueError("run length histograms changed")
    part = {k: old[k] for k in ("holdout_rows", "holdout_assets", "holdout_index_sha256",
                                "reference_flat_metrics_sha256", "reference_model_sha256")}
    return {**part, **info, "fit_contributions": table, "weight_sha256": digests,
            "changed": not np.array_equal(weights[BASE], weights[ADJUSTED])}, (fit, held, weights)


def _prepare(paths, hashes):
    meta = _read(paths["dataset_metadata"])
    names = validate_metadata_contract(meta, _read(paths["serving_dataset_metadata"]),
                                       _read(paths["serving_model_metadata"]))
    params = lgb.LGBMClassifier(**parameters(80, "multiclass")).get_params()
    feature = feature_policy_spec(meta, "full")
    prior, plan = _parents(paths, hashes, names, feature, params)
    rows, layout, payload = load_descriptors(paths["training_windows"])
    if layout["rows"] != plan["training_rows"] or payload != plan["descriptor_payload_bytes"]:
        raise ValueError("descriptor layout changed")
    parts, indices = [], {}
    for old, expected in zip(prior["partitions"], plan["partitions"], strict=True):
        seed = old["split_seed"]
        distribution = _read(paths[f"audit_split_{seed}"])
        if distribution["plan_sha256"] != hashes["audit_plan"]:
            raise ValueError("distribution plan changed")
        part, indices[seed] = _prepare_split(rows, old, expected, distribution, names)
        parts.append(part)
    policies = {BASE: prior["weight_policies"][BASE], ADJUSTED: {**POLICY, "rule_sha256": plan["rule_sha256"]}}
    settings = {k: prior[k] for k in ("data_kind", "rounds", "training_seed", "parameters", "normal_ratio",
                                     "early_stopping", "fit_eval_set", "context_encoding", "window_or_label_changed",
                                     "policy_or_seed_search", "reused_training_holdouts")}
    frozen = {"schema": "servicerobot.diagnosis.run_weights_plan.v1", **SCOPE, **settings,
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "lineage_sha256": hashes,
              "class_order": names, "rule": plan["rule"], "feature_policy": feature,
              "feature_policy_sha256": spec_hash(feature), "weight_policies": policies,
              "weight_policy_sha256": {k: spec_hash(v) for k, v in policies.items()},
              "partitions": parts, "planned_fits": 2 * sum(p["changed"] for p in parts),
              "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                              "lightgbm": lgb.__version__, "scikit_learn": sklearn.__version__}}
    return frozen, indices, (rows["y"], rows["groups"])


def _compare(folder, part, indices, plan, features, data):
    fit, held, weights = indices
    if array_hash(held) != part["holdout_index_sha256"]:
        raise ValueError("holdout changed after preflight")
    rows = {}
    for mode in (BASE, ADJUSTED):
        sub = folder / mode
        sub.mkdir()
        print(f"weight_policy={mode}", flush=True)
        spec = {**part, "sample_weight_sha256": part["weight_sha256"][mode]}
        row = _fit(sub, features, data, plan["class_order"], spec, (fit, held, weights[mode]),
                   plan["feature_policy"], plan["parameters"])
        rows[mode] = {**row, "weight_policy_sha256": plan["weight_policy_sha256"][mode]}
    path = folder / "weight_partition.json"
    write_json(path, {"split_seed": part["split_seed"], "experiments": rows})
    full = rows[BASE]
    return {"split_seed": part["split_seed"], "report_file": path.relative_to(folder.parent).as_posix(),
            "report_sha256": file_sha256(path),
            "full_metrics_reproduced": spec_hash(full["holdout_metrics"]) == part["reference_flat_metrics_sha256"],
            "full_model_reproduced": full["model_sha256"] == part["reference_model_sha256"],
            "macro_f1": {k: row["holdout_metrics"]["macro_f1"] for k, row in rows.items()}}


def benchmark(data_dir: Path, output: Path):
    started = time.perf_counter()
    for source in (data_dir, REFERENCE, AUDIT):
        validate_output(source, output, ROOT / "data/processed")
    paths = _inputs(data_dir)
    hashes = audit._hashes(paths)
    plan, indices, descriptors = _prepare(paths, hashes)
    validate_output(data_dir, output, ROOT / "data/processed")
    output.mkdir(parents=True, exist_ok=False)
    path = output / "run_plan.json"
    write_json(path, plan)
    digest = file_sha256(path)
    record_event(output, "run_started", plan_sha256=digest, planned_fits=plan["planned_fits"])

    def verify():
        if audit._hashes(paths) != hashes or file_sha256(path) != digest or _read(path) != plan:
            raise ValueError("inputs or frozen plan changed")

    completed = []
    try:
        verify()
        if plan["planned_fits"]:
            data = load_dataset(paths["training_windows"], with_features=False)
            if not all(np.array_equal(data[k], v) for k, v in zip(("y", "groups"), descriptors)):
                raise ValueError("feature and descriptor rows differ")
            del descriptors
            features = make_feature_matrix_batched(data.pop("X"), data.pop("S"))
            features.flags.writeable = False
        loop = time.perf_counter()
        for part in plan["partitions"]:
            seed = part["split_seed"]
            if not part["changed"]:
                record_event(output, "skipped_identical_weights", split_seed=seed)
                continue
            verify()
            folder = output / f"split-{seed}"
            folder.mkdir()
            result = _compare(folder, part, indices[seed], plan, features, data)
            completed.append(result)
            record_event(output, "partition_completed", **result)
            print(f"Completed {seed}: {result['macro_f1']}", flush=True)
        verify()
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = {"schema": "servicerobot.diagnosis.run_weights_report.v1", **SCOPE, "plan_sha256": digest,
                  "completed_at_utc": datetime.now(timezone.utc).isoformat(), "input_hashes_unchanged": True,
                  "completed_fits": 2 * len(completed), "completed_partitions": completed,
                  "resources": {"loop_seconds": round(time.perf_counter() - loop, 4),
                                "elapsed_seconds": round(time.perf_counter() - started, 4),
                                "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
                                "rss_source": "resource.getrusage_RUSAGE_SELF", "platform": sys.platform},
                  "limitations": ["reused_training_holdouts_not_independent_or_pooled",
                                  "runs_are_retained_windows_not_independent_faults",
                                  "legacy_frozen_encoding_may_include_historical_validation_vocabulary"]}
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
    benchmark(**vars(parser.parse_args()))
