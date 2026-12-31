"""Halve the minimum leaf setting on two fixed Training robot splits."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import resource
import sys
import time

import lightgbm as lgb
import numpy as np

import audit_first_leaves as first
import audit_rare_rounds as prior
import benchmark_min_child as base
import benchmark_leaf_budget as leaf
from audit_diagnosis_fit_runs import _hashes
from audit_holdout_runs import SERVING
from audit_robot_sensitivity import _read
from benchmark_centered import _fit, array_hash
from benchmark_diagnosis import validate_output, write_json
from benchmark_robot_weights import SCOPE
from pdm_runtime import make_feature_matrix_batched
from train_diagnosis import ROOT, file_sha256, record_event

SOURCE = ROOT / "docs/experiments/diagnosis-first-leaves-20261230"
FIRST_REPORT = "b5c22ae6ad6c5ce1a49a91c5e696648f2f03162e127848ae930a5841f40e3977"
CONTROL, CANDIDATE = MODES = ("control", "child20")
LIMITS = {CONTROL: 40, CANDIDATE: 20}
PLAN = "servicerobot.diagnosis.small_child_plan.v1"
REPORT = "servicerobot.diagnosis.small_child_report.v1"


def configurations(rounds):
    base = leaf.configurations(rounds)[leaf.CONTROL]
    if base["min_child_samples"] != LIMITS[CONTROL]:
        raise ValueError("baseline minimum changed")
    return {CONTROL: base, CANDIDATE: {**base, "min_child_samples": LIMITS[CANDIDATE]}}


def check_native(params, mode, rounds, classes):
    leaf.check_native(params, leaf.CONTROL, rounds, classes)
    if mode not in MODES or params.get("min_data_in_leaf") != LIMITS[mode]:
        raise ValueError("native minimum differs")


def _prepare(data_dir):
    # Use the public chain for later replays; training also checks the rotating weights below.
    plan, paths, data, indices = base._prepare(data_dir)
    hashes = dict(plan["lineage_sha256"])

    def bind(key, path, digest):
        paths[key], hashes[key] = path, digest
        return _read(path, digest)

    report = bind("first_report", SOURCE / "first_leaves_report.json", FIRST_REPORT)
    previous = bind("first_plan", SOURCE / "run_plan.json", report["plan_sha256"])
    lineage = previous["lineage_sha256"]
    if (not report["input_hashes_unchanged"] or previous["partitions"] != plan["partitions"]
            or previous["class_order"] != plan["class_order"] or previous["rule"] != first.RULE
            or any(lineage[k] != v for k, v in plan["lineage_sha256"].items())):
        raise ValueError("prior audit differs")
    saved = {}
    for key, digest in lineage.items():
        if key.endswith(".py"):
            path = ROOT / "src" / key
        elif key.startswith("public/"):
            path = prior.SOURCE / key.removeprefix("public/")
        elif key.startswith("prior/"):
            path = first.SOURCE / key.removeprefix("prior/")
        elif key.endswith(".lgb.txt"):
            saved[key] = digest
            continue
        else:
            continue
        paths[key], hashes[key] = path, digest
    original = _read(paths["public/run_plan.json"], hashes["public/run_plan.json"])
    if original != {**plan, "created_at_utc": original["created_at_utc"]}:
        raise ValueError("baseline plan changed")
    for part, item in zip(plan["partitions"], report["completed_partitions"], strict=True):
        seed = part["split_seed"]
        old = bind(f"first_{seed}", SOURCE / f"split-{seed}.json", item["report_sha256"])
        support = np.bincount(data["y"][indices[seed][0]], minlength=len(plan["class_order"]))
        if (old["split_seed"] != seed or item["split_seed"] != seed or old["plan_sha256"] != report["plan_sha256"]
                or old["fit_support"] != support.tolist() or not item["first_histograms_verified"]
                or not item["fit_leaf_counts_verified"] or not item["raw_and_predictions_verified"]):
            raise ValueError("prior first-round evidence differs")
    paths["benchmark_small_child.py"] = Path(__file__).resolve()
    hashes["benchmark_small_child.py"] = file_sha256(paths["benchmark_small_child.py"])
    if _hashes(paths) != hashes or len(saved) != 4:
        raise ValueError("prior inputs changed")
    plan.update(schema=PLAN, lineage_sha256=hashes, previous_models_sha256=saved, modes=list(MODES),
                parameters=configurations(80), first_round=first.RULE)
    plan["metrics"].append("first_round_target_routes")
    plan["run_rule"]["transition_axes"] = list(MODES)
    return plan, paths, data, indices


def verify_previous(models, plan, paths):
    def evidence(name):
        key = "public/" + name
        digest = plan["lineage_sha256"][key]
        prior._check(models / name, digest)
        return _read(paths[key], digest)

    old = evidence("run_plan.json")
    pairs = evidence("paired_counts.json")
    report = evidence("child_report.json")
    for part, item, pair in zip(old["partitions"], report["completed_partitions"], pairs["partitions"], strict=True):
        folder = f"split-{part['split_seed']}"
        rows = evidence(folder + "/child_partition.json")["experiments"]
        if pair["split_seed"] != part["split_seed"] or item["split_seed"] != part["split_seed"]:
            raise ValueError("previous split differs")
        for mode, row in rows.items():
            key = f"{folder}/{mode}/full.lgb.txt"
            manifest = evidence(f"{folder}/{mode}/full.json")
            if (plan["previous_models_sha256"][key] != row["model_sha256"]
                    or any(row[k] != v for k, v in manifest.items())):
                raise ValueError("previous manifest differs")
            prior.restore(models / key, row, mode, old, part, pair["tree_sizes"][mode])


def _compare(folder, plan, part, data, features, indices):
    names, configs, rounds = plan["class_order"], plan["parameters"], plan["rounds"]
    held = indices[1]
    if (configs != configurations(rounds) or array_hash(held) != part["holdout_index_sha256"]
            or array_hash(data["y"][held]) != part["holdout_labels_sha256"]):
        raise ValueError("configuration or holdout changed")
    rows = {}
    for mode in MODES:
        sub = folder / mode
        sub.mkdir()
        print(f"configuration={mode} min_child_samples={LIMITS[mode]}", flush=True)
        row = _fit(sub, features, data, names, part, indices, plan["feature_policy"], configs[mode])
        path = sub / "full.lgb.txt"
        if (row["parameters"] != configs[mode] or file_sha256(path) != row["model_sha256"]
                or row["actual_iterations"] != rounds or not row["reloaded_scores_match"]):
            raise ValueError("model or training budget differs")
        native = lgb.Booster(model_file=str(path)).params
        check_native(native, mode, rounds, len(names))
        if mode == CONTROL:
            leaf.verify_control(row, part)
        elif native != {**rows[CONTROL]["native_parameters"], "min_data_in_leaf": LIMITS[mode]}:
            raise ValueError("additional native parameter changed")
        rows[mode] = {**row, "native_parameters": native}
    path = folder / "child_partition.json"
    write_json(path, {"split_seed": part["split_seed"], "experiments": rows})
    return {"split_seed": part["split_seed"], "report_file": path.relative_to(folder.parent).as_posix(),
            "report_sha256": file_sha256(path), "only_min_data_in_leaf_changed": True,
            "control_model_reproduced": True, "control_metrics_reproduced": True,
            "macro_f1": {mode: row["holdout_metrics"]["macro_f1"] for mode, row in rows.items()}}


def benchmark(data_dir: Path, output: Path, models: Path):
    start = time.perf_counter()
    for directory in (data_dir, models, ROOT / "docs/experiments"):
        validate_output(directory, output, SERVING)
    plan, paths, data, indices = _prepare(data_dir)
    validate_output(data_dir, output, SERVING)
    verify_previous(models, plan, paths)
    if plan["planned_fits"] != 2 * len(plan["partitions"]):
        raise ValueError("incorrect fit budget")
    output.mkdir(parents=True, exist_ok=False)
    path = output / "run_plan.json"
    write_json(path, plan)
    digest = file_sha256(path)
    record_event(output, "run_started", plan_sha256=digest, planned_fits=plan["planned_fits"])

    def verify():
        for name, sha in plan["previous_models_sha256"].items():
            prior._check(models / name, sha)
        if _read(path, digest) != plan or _hashes(paths) != plan["lineage_sha256"]:
            raise ValueError("plan or inputs changed")

    completed = []
    try:
        verify()
        features = make_feature_matrix_batched(data.pop("X"), data.pop("S"))
        features.flags.writeable = False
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
        if 2 * len(completed) != plan["planned_fits"]:
            raise ValueError("incomplete comparison")
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = {"schema": REPORT, **SCOPE, "plan_sha256": digest, "input_hashes_unchanged": True,
                  "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                  "completed_fits": 2 * len(completed), "completed_partitions": completed,
                  "resources": {"elapsed_seconds": round(time.perf_counter() - start, 4), "platform": sys.platform,
                                "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024},
                  "limitations": ["reused_training_holdouts_not_independent_or_pooled",
                                  "insufficient_rare_class_support", "legacy_frozen_vocabulary",
                                  "runs_not_physical_events"]}
        path_report = output / "child_report.json"
        write_json(path_report, report)
        record_event(output, "run_completed", report_sha256=file_sha256(path_report))
        return report
    except Exception as error:
        record_event(output, "run_failed", error_type=type(error).__name__, detail=str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    benchmark(**vars(parser.parse_args()))
