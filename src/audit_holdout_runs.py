"""Replay the frozen equal-run comparison and audit contiguous holdout outcomes."""
import argparse
from pathlib import Path
import resource
import sys
import time

import lightgbm as lgb
import numpy as np

from audit_diagnosis_fit_runs import _hashes
from audit_diagnosis_temporal import load_descriptors
from audit_equal_run_pairs import compare_predictions
from audit_robot_sensitivity import _read
from benchmark_centered import array_hash, metrics_with_assets, policy_frame, robot_scores
from benchmark_diagnosis import validate_output, write_json
from benchmark_extra_trees import SPLIT_SEEDS, check_native
from diagnosis_equal_runs import CONTROL, MODES
from diagnosis_holdout_runs import RULE, check_totals, summarize
from pdm_runtime import make_feature_matrix_batched
from train_diagnosis import ROOT, file_sha256, load_dataset, record_event, validate_metadata_contract

SOURCE = ROOT / "docs/experiments/diagnosis-equal-runs-20261223"
SERVING = ROOT / "data/processed"
REPORT = "2484c3b194f1e723963728fb90d24b3ab7c6f8f88749b55a85b66457c5ff3d7d"
PAIRS = "d3c45a929475c850c18598020f79de41937b2cf389708b3e7581ff5375ac732c"
SCOPE = {"diagnostic_only": True, "model_trained": False, "official_validation_read": False,
         "operating_model_evaluated": False, "threshold_changed": False, "automatic_promotion": False}


def holdout(rows, part):
    robots = rows["groups"].astype(str, copy=False)
    held = np.flatnonzero(np.isin(robots, part["holdout_assets"]))
    fit = np.flatnonzero(np.isin(robots, part["fit_assets"]))
    if (set(part["holdout_assets"]) & set(part["fit_assets"]) or len(held) + len(fit) != len(robots)
            or np.unique(robots[held]).tolist() != part["holdout_assets"]
            or np.unique(robots[fit]).tolist() != part["fit_assets"]
            or len(held) != part["holdout_rows"] or array_hash(held) != part["holdout_index_sha256"]
            or array_hash(fit) != part["fit_index_sha256"]
            or array_hash(rows["y"][held]) != part["holdout_labels_sha256"]):
        raise ValueError("robot membership, index order or held labels differ")
    return held


def _prepare(data_dir, models):
    paths, expected = {}, {}

    def bind(key, path, digest):
        paths[key], expected[key] = path, digest
        return path

    def evidence(name, digest):
        # Check that private experiment metadata and the published record still agree.
        bind("local/" + name, models / name, digest)
        return _read(bind(name, SOURCE / name, digest), digest)

    report = evidence("weight_report.json", REPORT)
    prior = evidence("run_plan.json", report["plan_sha256"])
    pairs = evidence("paired_counts.json", PAIRS)
    lineage = prior["lineage_sha256"]
    names = prior["class_order"]
    if (report["completed_fits"] != 4 or not report["input_hashes_unchanged"]
            or pairs["report_sha256"] != REPORT or pairs["columns"] != ["actual", *MODES, "windows"]
            or pairs["class_order"] != names or prior["data_kind"] != "aihub_recorded"
            or prior["feature_policy"]["policy"] != "full" or prior["feature_policy"]["output_features"] != 249
            or [p["split_seed"] for p in prior["partitions"]] != list(SPLIT_SEEDS)):
        raise ValueError("unexpected recorded comparison")
    for key, digest in lineage.items():
        if key.endswith(".py"):
            bind(key, ROOT / "src" / key, digest)
    bind("audit_equal_run_pairs.py", ROOT / "src/audit_equal_run_pairs.py", pairs["script_sha256"])
    bind("training_windows", data_dir / "enhanced_train.npz", lineage["training_windows"])
    metadata = []
    for key, path in (("dataset_metadata", data_dir / "enhanced_meta.json"),
                      ("serving_dataset_metadata", SERVING / "enhanced_meta.json"),
                      ("serving_model_metadata", SERVING / "robot_pdm_enhanced_meta.json")):
        metadata.append(_read(bind(key, path, lineage[key]), lineage[key]))
    if validate_metadata_contract(*metadata) != names:
        raise ValueError("class order changed")
    experiments = {}
    for part, item, pair in zip(prior["partitions"], report["completed_partitions"], pairs["partitions"], strict=True):
        seed = part["split_seed"]
        child = evidence(f"split-{seed}/weight_partition.json", item["report_sha256"])
        rows = child["experiments"]
        if (seed != item["split_seed"] or seed != pair["split_seed"] or seed != child["split_seed"]
                or pair["holdout_index_sha256"] != part["holdout_index_sha256"] or not pair["both_metrics_reproduced"]
                or set(rows) != set(MODES) or set(pair["by_robot"]) != set(part["holdout_assets"])):
            raise ValueError("partition evidence differs")
        for mode, row in rows.items():
            prefix = f"split-{seed}/{mode}/"
            manifest = evidence(prefix + "full.json", row["manifest_sha256"])
            if (any(row[k] != v for k, v in manifest.items()) or row["class_order"] != names
                    or row["feature_policy"] != prior["feature_policy"] or row["model_file"] != "full.lgb.txt"
                    or row["sample_weight_sha256"] != part["weight_sha256"][mode] or not row["reloaded_scores_match"]):
                raise ValueError("unexpected model or weight policy")
            bind(prefix + "full.lgb.txt", models / prefix / "full.lgb.txt", row["model_sha256"])
        experiments[seed] = rows, pair
    if _hashes(paths) != expected:
        raise ValueError("recorded model, code, dataset or local evidence changed")
    for filename in ("audit_holdout_runs.py", "diagnosis_holdout_runs.py"):
        paths[filename] = ROOT / "src" / filename
        expected[filename] = file_sha256(paths[filename])
    rows, _, _ = load_descriptors(paths["training_windows"])
    indices = {p["split_seed"]: holdout(rows, p) for p in prior["partitions"]}
    plan = {"schema": "servicerobot.diagnosis.holdout_runs_plan.v1", **SCOPE, "lineage_sha256": expected,
            "rule": RULE, "class_order": names, "feature_policy": prior["feature_policy"],
            "partitions": [{k: p[k] for k in ("split_seed", "holdout_assets", "holdout_rows",
                                              "holdout_index_sha256", "holdout_labels_sha256")}
                           for p in prior["partitions"]],
            "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "lightgbm": lgb.__version__}}
    return plan, paths, rows, indices, experiments


def _predict(paths, data, held, names, policy, rows, pair):
    # Keep aligned predictions in memory until run aggregation. The parent replay
    # publishes only counts, so reuse its marginal and robot checks before slicing.
    features = make_feature_matrix_batched(data["X"][held], data["S"][held])
    frame = policy_frame(features, np.arange(len(held)), policy)
    del features
    y, robots = data["y"][held], data["groups"][held]
    predictions = {}
    for mode in MODES:
        row = rows[mode]
        path = paths[f"split-{pair['split_seed']}/{mode}/full.lgb.txt"]
        model = lgb.Booster(model_file=str(path))
        check_native(model.params, CONTROL, 80, len(names))
        if model.params != row["native_parameters"] or model.current_iteration() != row["actual_iterations"]:
            raise ValueError("native settings changed")
        scores = model.predict(frame, num_threads=2)
        metrics = metrics_with_assets(y, scores, robots, names)
        if metrics != row["holdout_metrics"] or robot_scores(metrics) != row["per_robot_class_metrics"]:
            raise ValueError("held metrics changed")
        predictions[mode] = scores.argmax(axis=1)
    reproduced = compare_predictions(y, robots, predictions, names, rows)
    if reproduced["by_robot"] != pair["by_robot"]:
        raise ValueError("paired window counts changed")
    return predictions


def audit(data_dir: Path, models: Path, output: Path):
    start = time.perf_counter()
    for source in (data_dir, models, SOURCE):
        validate_output(source, output, SERVING)
    if any(p.is_symlink() for p in (models, *models.parents)):
        raise ValueError("expected regular model folder")
    plan, paths, rows, indices, experiments = _prepare(data_dir, models)
    output.mkdir(parents=True, exist_ok=False)
    plan_path = output / "run_plan.json"
    write_json(plan_path, plan)
    digest = file_sha256(plan_path)
    record_event(output, "audit_started", plan_sha256=digest)

    def verify():
        if _hashes(paths) != plan["lineage_sha256"] or file_sha256(plan_path) != digest:
            raise ValueError("audit inputs or plan changed")

    completed = []
    try:
        verify()
        data = load_dataset(paths["training_windows"], with_features=False)
        if not all(np.array_equal(data[k], rows[k]) for k in ("groups", "y")):
            raise ValueError("descriptor alignment changed")
        for part in plan["partitions"]:
            seed = part["split_seed"]
            held, names = indices[seed], plan["class_order"]
            models_info, pair = experiments[seed]
            predictions = _predict(paths, data, held, names, plan["feature_policy"], models_info, pair)
            result = summarize(rows["y"][held], rows["groups"][held], rows["target_times"][held], predictions, names)
            check_totals(result, pair, names)
            path = output / f"split-{seed}.json"
            write_json(path, {"split_seed": seed, "plan_sha256": digest, **result})
            totals = result["overall"]
            item = {"split_seed": seed, "report_file": path.name, "report_sha256": file_sha256(path),
                    "paired_counts_reproduced": True, "windows": part["holdout_rows"],
                    "fault_runs": totals["fault"]["runs"], "normal_runs": totals["normal"]["runs"]}
            completed.append(item)
            record_event(output, "partition_completed", **item)
            print(f"split={seed} verified={item['windows']} fault_runs={item['fault_runs']} normal_runs={item['normal_runs']}",
                  flush=True)
        verify()
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = {"schema": "servicerobot.diagnosis.holdout_runs.v1", **SCOPE, "plan_sha256": digest,
                  "input_hashes_unchanged": True, "completed_partitions": completed,
                  "resources": {"elapsed_seconds": round(time.perf_counter() - start, 4), "platform": sys.platform,
                                "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024},
                  "limitations": ["runs_not_physical_events", "reused_overlapping_holdouts", "rare_class_support",
                                  "one_hit_does_not_mean_consistent_detection", "legacy_frozen_vocabulary"]}
        path = output / "holdout_runs_report.json"
        write_json(path, report)
        record_event(output, "audit_completed", report_sha256=file_sha256(path))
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
