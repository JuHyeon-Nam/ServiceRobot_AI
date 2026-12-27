"""Replay only fit windows of the frozen leaf comparison. Not a performance evaluation."""
import argparse
from pathlib import Path
import resource
import sys
import time

import lightgbm as lgb
import numpy as np

import audit_score_ranks as held
import benchmark_leaf_budget as train
from audit_diagnosis_fit_runs import _hashes
from audit_leaf_pairs import tree_sizes
from audit_robot_sensitivity import _read
from benchmark_centered import array_hash, policy_frame, spec_hash
from benchmark_diagnosis import validate_output, write_json
from diagnosis_evaluation import class_weights
from diagnosis_fit_ranks import FIT_RULE, FitCounts, MODES
from pdm_runtime import make_feature_matrix_batched
from train_diagnosis import ROOT, file_sha256, record_event

SOURCE = ROOT / "docs/experiments/diagnosis-score-ranks-20261226"
REPORT = "fe545ecb1c4e0118d565fc4616998b61d8abf073b57aad1ec1a585ec3be86765"
BATCH = 4096
SCOPE = {**held.SCOPE, "fit_only": True, "holdout_repredicted": False, "out_of_sample_evaluation": False}


def fit_rows(data, part, names):
    # The previous audit returns held indices only. Reconstruct fit in original
    # NPZ order and require all the training-time fingerprints, including weights.
    groups, y = data["groups"], data["y"]
    fit = np.flatnonzero(np.isin(groups, part["fit_assets"]))
    other = held.holdout(data, part)
    robots, codes = np.unique(groups[fit], return_inverse=True)
    labels = y[fit]
    counts = np.zeros((len(names), len(robots)), dtype=np.int64)
    np.add.at(counts, (labels, codes), 1)
    if (len(fit) != part["fit_rows"] or len(other) + len(fit) != len(y)
            or robots.tolist() != part["fit_assets"] or spec_hash(robots.tolist()) != part["fit_assets_sha256"]
            or array_hash(fit) != part["fit_index_sha256"] or array_hash(labels) != part["fit_labels_sha256"]
            or array_hash(codes) != part["fit_robot_codes_sha256"] or array_hash(counts) != part["fit_counts_sha256"]
            or array_hash(class_weights(labels, "sqrt_balanced"), "<f8") != part["sample_weight_sha256"]):
        raise ValueError("fit roster, order, class counts or weights differ")
    return fit, codes, counts


def restore(paths, seed, rows, pair, classes):
    models = {}
    for mode, row in rows.items():
        path = paths[f"split-{seed}/{mode}/full.lgb.txt"]
        model = lgb.Booster(model_file=str(path))
        rounds = row["actual_iterations"]
        train.check_native(model.params, mode, rounds, classes)
        if (model.params != row["native_parameters"] or model.current_iteration() != rounds
                or model.num_feature() != 249 or model.num_model_per_iteration() != classes
                or tree_sizes(model, mode, rounds * classes) != pair["tree_sizes"][mode]):
            raise ValueError("native model or tree structure differs")
        models[mode] = model
    return models


def _prepare(data_dir, models):
    # This checks the 12/25 manifests, feature/label contract and actual model
    # hashes. No held feature matrix or predictions are made by this preflight.
    prior, paths, data, saved = held._prepare(data_dir, models)
    hashes = dict(prior["lineage_sha256"])

    def evidence(name, digest):
        key = "held/" + name
        paths[key], hashes[key] = SOURCE / name, digest
        return _read(paths[key], digest)

    report = evidence("score_ranks_report.json", REPORT)
    old = evidence("run_plan.json", report["plan_sha256"])
    if old != prior or old["rule"]["axes"] != list(MODES) or not report["input_hashes_unchanged"]:
        raise ValueError("previous score audit no longer matches")
    key = "published/run_plan.json"
    training = _read(paths[key], hashes[key])
    if (training["weight_mode"] != "sqrt_balanced" or training["normal_ratio"] is not None
            or training["feature_policy"]["policy"] != "full" or training["context_encoding"] != "numeric"):
        raise ValueError("unexpected training policy")
    names = old["class_order"]
    parts, prepared = [], {}
    for part, item in zip(training["partitions"], report["completed_partitions"], strict=True):
        seed = part["split_seed"]
        child = evidence(f"split-{seed}.json", item["report_sha256"])
        _, rows, pair = saved[seed]
        axes = {r: [c["axes"] for c in cells] for r, cells in child["by_robot"].items()}
        if (item["split_seed"] != seed or child["split_seed"] != seed or axes != pair["by_robot"]
                or child["plan_sha256"] != report["plan_sha256"] or not item["stable_sort_verified"]
                or not item["metrics_and_pairs_reproduced"]):
            raise ValueError("held evidence or paired counts differ")
        fit, codes, counts = fit_rows(data, part, names)
        prepared[seed] = (fit, codes, counts, restore(paths, seed, rows, pair, len(names)))
        parts.append({k: v for k, v in part.items() if k.startswith("fit_") or k in (
            "split_seed", "holdout_index_sha256", "holdout_assets", "holdout_rows", "sample_weight_sha256")})
    for script in ("audit_fit_ranks.py", "diagnosis_fit_ranks.py"):
        paths[script] = ROOT / "src" / script
        hashes[script] = file_sha256(paths[script])
    if _hashes(paths) != hashes:
        raise ValueError("inputs changed before fit replay")
    plan = {"schema": "servicerobot.diagnosis.fit_ranks_plan.v1", **SCOPE, "lineage_sha256": hashes,
            "data_kind": old["data_kind"], "environment": old["environment"], "rule": FIT_RULE,
            "batch_rows": BATCH, "prediction_threads": 2, "class_order": names,
            "feature_policy": old["feature_policy"], "partitions": parts}
    return plan, paths, data, prepared


def _partition(plan, part, data, prepared):
    fit, codes, counts, models = prepared
    if (array_hash(fit) != part["fit_index_sha256"] or array_hash(data["y"][fit]) != part["fit_labels_sha256"]
            or array_hash(codes) != part["fit_robot_codes_sha256"] or array_hash(counts) != part["fit_counts_sha256"]):
        raise ValueError("fit inputs changed after preparation")
    result = FitCounts(plan["class_order"], part["fit_assets"])
    batch = plan["batch_rows"]
    for start in range(0, len(fit), batch):
        chunk = slice(start, start + batch)
        ids = fit[chunk]
        frame = policy_frame(make_feature_matrix_batched(data["X"][ids], data["S"][ids]),
                             np.arange(len(ids)), plan["feature_policy"])
        scores = {k: model.predict(frame, num_threads=plan["prediction_threads"]) for k, model in models.items()}
        result.add(data["y"][ids], codes[chunk], scores)
    return result.result(counts)


def audit(data_dir: Path, models: Path, output: Path):
    start = time.perf_counter()
    for source in (data_dir, models, ROOT / "docs/experiments"):
        validate_output(source, output, held.SERVING)
    plan, paths, data, prepared = _prepare(data_dir, models)
    validate_output(data_dir, output, held.SERVING)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "run_plan.json"
    write_json(path, plan)
    digest = file_sha256(path)
    record_event(output, "audit_started", plan_sha256=digest)

    def verify():
        if _read(path, digest) != plan or _hashes(paths) != plan["lineage_sha256"]:
            raise ValueError("fit replay plan or inputs changed")

    completed = []
    try:
        verify()
        for part in plan["partitions"]:
            seed = part["split_seed"]
            result = _partition(plan, part, data, prepared[seed])
            verify()
            target = output / f"split-{seed}.json"
            write_json(target, {"split_seed": seed, "plan_sha256": digest, **result})
            item = {"split_seed": seed, "report_file": target.name, "report_sha256": file_sha256(target),
                    "fit_windows": result["windows"], "robots": len(result["by_robot"]),
                    "stable_sort_verified": True, "confusion_matrices_verified": True}
            completed.append(item)
            record_event(output, "partition_completed", **item)
            print(f"split={seed} fit={item['fit_windows']} robots={item['robots']} "
                  "ranks=verified matrices=verified", flush=True)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = {"schema": "servicerobot.diagnosis.fit_ranks.v1", **SCOPE, "plan_sha256": digest,
                  "input_hashes_unchanged": True, "completed_partitions": completed,
                  "resources": {"elapsed_seconds": round(time.perf_counter() - start, 4), "platform": sys.platform,
                                "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024},
                  "limitations": ["in_sample_only", "overlapping_training_splits", "legacy_frozen_vocabulary",
                                  "rare_classes", "windows_not_failure_events"]}
        target = output / "fit_ranks_report.json"
        write_json(target, report)
        record_event(output, "audit_completed", report_sha256=file_sha256(target))
        return report
    except Exception as error:
        record_event(output, "audit_failed", error_type=type(error).__name__)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    audit(**vars(parser.parse_args()))
