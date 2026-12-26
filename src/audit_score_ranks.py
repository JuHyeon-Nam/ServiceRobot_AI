"""Audit ranking changes in a pinned Training-only comparison. Never fit or tune."""
import argparse
from pathlib import Path
import resource
import sys
import time

import lightgbm as lgb
import numpy as np

import audit_leaf_pairs as leaf
import benchmark_leaf_budget as train
from audit_diagnosis_fit_runs import _hashes
from audit_holdout_runs import holdout, SERVING
from audit_robot_sensitivity import _read
from benchmark_centered import metrics_with_assets, policy_frame, robot_scores
from benchmark_diagnosis import validate_output, write_json
from diagnosis_score_ranks import MODES, RULE, summarize
from pdm_runtime import make_feature_matrix_batched
from train_diagnosis import ROOT, file_sha256, record_event

SOURCE = ROOT / "docs/experiments/diagnosis-leaf-budget-20261225"
REPORT = "8af4e8bb96c337474eb31e6b44b0e0c753f40d736012323aa4484a174797b90e"
PAIRS = "991ffd489ea8fe585c513fc5d66009808effd289e8ce1286d91a264761f07063"
SCOPE = {"diagnostic_only": True, "model_trained": False, "official_validation_read": False,
         "operating_model_evaluated": False, "threshold_changed": False, "automatic_promotion": False}


def _prepare(data_dir, models):
    if any(path.is_symlink() for path in (models, *models.parents)):
        raise ValueError("expected regular model directory")
    expected, paths, data, indices = train._prepare(data_dir)
    hashes = dict(expected["lineage_sha256"])

    def bind(key, path, digest):
        paths[key], hashes[key] = path, digest

    def evidence(name, digest):
        bind("local/" + name, models / name, digest)
        bind("published/" + name, SOURCE / name, digest)
        return _read(SOURCE / name, digest)

    report = evidence("leaf_report.json", REPORT)
    old = evidence("run_plan.json", report["plan_sha256"])
    paired = evidence("paired_counts.json", PAIRS)
    if (old != {**expected, "created_at_utc": old["created_at_utc"]}
            or report["completed_fits"] != 4 or not report["input_hashes_unchanged"]
            or paired["report_sha256"] != REPORT or paired["class_order"] != old["class_order"]
            or paired["columns"] != RULE["cell_axes"] or old["modes"] != list(MODES)
            or old["data_kind"] != "aihub_recorded" or old["feature_policy"]["output_features"] != 249):
        raise ValueError("unexpected leaf comparison or inputs")
    bind("audit_leaf_pairs.py", ROOT / "src/audit_leaf_pairs.py", paired["script_sha256"])
    for script in ("audit_score_ranks.py", "diagnosis_score_ranks.py"):
        path = ROOT / "src" / script
        bind(script, path, file_sha256(path))

    parts, prepared = [], {}
    for part, item, pair in zip(old["partitions"], report["completed_partitions"], paired["partitions"], strict=True):
        seed = part["split_seed"]
        prefix = f"split-{seed}/"
        child = evidence(prefix + "leaf_partition.json", item["report_sha256"])
        rows = child["experiments"]
        held = holdout(data, part)
        if (not np.array_equal(held, indices[seed][1]) or seed != item["split_seed"]
                or seed != pair["split_seed"] or seed != child["split_seed"]
                or pair["holdout_index_sha256"] != part["holdout_index_sha256"]
                or not pair["both_metrics_reproduced"] or set(rows) != set(MODES)
                or set(pair["by_robot"]) != set(part["holdout_assets"])):
            raise ValueError("unexpected membership or partition")
        train.verify_control(rows[train.CONTROL], part)
        for mode, row in rows.items():
            folder = prefix + mode + "/"
            manifest = evidence(folder + "full.json", row["manifest_sha256"])
            if (any(row[k] != v for k, v in manifest.items()) or row["model_file"] != "full.lgb.txt"
                    or row["parameters"] != old["parameters"][mode] or row["class_order"] != old["class_order"]
                    or row["feature_policy"] != old["feature_policy"] or not row["reloaded_scores_match"]
                    or row["actual_iterations"] != old["rounds"]
                    or any(row[k] != part[k] for k in ("fit_index_sha256", "fit_labels_sha256", "sample_weight_sha256"))):
                raise ValueError("model or fit contract changed")
            key = folder + "full.lgb.txt"
            bind(key, models / key, row["model_sha256"])
        prepared[seed] = held, rows, pair
        parts.append({k: part[k] for k in ("split_seed", "fit_rows", "holdout_rows", "holdout_assets",
                                           "fit_index_sha256", "fit_labels_sha256", "fit_robot_codes_sha256",
                                           "fit_counts_sha256", "sample_weight_sha256", "holdout_index_sha256",
                                           "holdout_labels_sha256")})
    if _hashes(paths) != hashes:
        raise ValueError("model, data, code or local evidence changed")
    plan = {"schema": "servicerobot.diagnosis.score_ranks_plan.v1", **SCOPE, "lineage_sha256": hashes,
            "data_kind": old["data_kind"], "environment": old["environment"], "rule": RULE,
            "class_order": old["class_order"], "feature_policy": old["feature_policy"], "partitions": parts}
    return plan, paths, data, prepared


def _score(path, frame, y, robots, names, row, mode, sizes):
    model = lgb.Booster(model_file=str(path))
    rounds = row["actual_iterations"]
    train.check_native(model.params, mode, rounds, len(names))
    if (model.params != row["native_parameters"] or model.current_iteration() != rounds
            or model.num_feature() != 249 or leaf.tree_sizes(model, mode, rounds * len(names)) != sizes):
        raise ValueError("native configuration or tree structure changed")
    scores = model.predict(frame, num_threads=2)
    metrics = metrics_with_assets(y, scores, robots, names)
    if metrics != row["holdout_metrics"] or robot_scores(metrics) != row["per_robot_class_metrics"]:
        raise ValueError("robot or overall metrics differ")
    return scores


def _partition(plan, paths, data, seed, prepared):
    held, rows, pair = prepared
    names = plan["class_order"]
    y, robots = data["y"][held], data["groups"][held]
    frame = policy_frame(make_feature_matrix_batched(data["X"][held], data["S"][held]),
                         np.arange(len(held)), plan["feature_policy"])
    # Unlike the previous replay, retain both nine-column arrays until rank reduction.
    scores = {mode: _score(paths[f"split-{seed}/{mode}/full.lgb.txt"], frame, y, robots, names,
                           rows[mode], mode, pair["tree_sizes"][mode]) for mode in MODES}
    return summarize(y, robots, scores, names, pair["by_robot"])


def audit(data_dir: Path, models: Path, output: Path):
    start = time.perf_counter()
    for source in (data_dir, models, ROOT / "docs/experiments"):
        validate_output(source, output, SERVING)
    plan, paths, data, prepared = _prepare(data_dir, models)
    validate_output(data_dir, output, SERVING)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "run_plan.json"
    write_json(path, plan)
    digest = file_sha256(path)
    record_event(output, "audit_started", plan_sha256=digest)

    def verify():
        if _read(path, digest) != plan or _hashes(paths) != plan["lineage_sha256"]:
            raise ValueError("plan or audit inputs changed")

    completed = []
    try:
        verify()
        for part in plan["partitions"]:
            seed = part["split_seed"]
            result = _partition(plan, paths, data, seed, prepared[seed])
            verify()
            target = output / f"split-{seed}.json"
            write_json(target, {"split_seed": seed, "plan_sha256": digest, **result})
            item = {"split_seed": seed, "report_file": target.name, "report_sha256": file_sha256(target),
                    "windows": part["holdout_rows"], "metrics_and_pairs_reproduced": True,
                    "stable_sort_verified": True, "new_miss": result["transitions"]["new_miss"]["windows"]}
            completed.append(item)
            record_event(output, "partition_completed", **item)
            print(f"split={seed} windows={item['windows']} new_miss={item['new_miss']} "
                  "metrics=verified pairs=verified stable_sort=verified", flush=True)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = {"schema": "servicerobot.diagnosis.score_ranks.v1", **SCOPE, "plan_sha256": digest,
                  "input_hashes_unchanged": True, "completed_partitions": completed,
                  "resources": {"elapsed_seconds": round(time.perf_counter() - start, 4), "platform": sys.platform,
                                "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024},
                  "limitations": ["overlapping_training_holdouts", "not_calibrated_probabilities",
                                  "legacy_frozen_vocabulary", "rare_classes", "windows_not_failure_events"]}
        target = output / "score_ranks_report.json"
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
