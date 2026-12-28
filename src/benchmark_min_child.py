"""One predeclared min_child_samples contrast on two fixed Training robot splits."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import resource
import sys
import time

import lightgbm as lgb
import numpy as np

import audit_fit_ranks as fit
import audit_score_ranks as held
import benchmark_leaf_budget as leaf
from audit_diagnosis_fit_runs import _hashes
from audit_holdout_runs import SERVING
from audit_robot_sensitivity import _read
from benchmark_centered import _fit, array_hash
from benchmark_diagnosis import validate_output, write_json
from benchmark_robot_weights import SCOPE
from pdm_runtime import make_feature_matrix_batched
from train_diagnosis import ROOT, file_sha256, record_event

SOURCE = ROOT / "docs/experiments/diagnosis-fit-ranks-20261227"
FIT_REPORT = "710abd2cca5f8a640a0d12366cdfc7673dfde8e3aa5b5bb23c2c70c3b5b26402"
CONTROL, CANDIDATE = MODES = ("control", "child160")
LIMITS = {CONTROL: 40, CANDIDATE: 160}
PLAN = "servicerobot.diagnosis.min_child_plan.v1"
REPORT = "servicerobot.diagnosis.min_child_report.v1"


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
    plan, paths, data, indices = leaf._prepare(data_dir)
    hashes = dict(plan["lineage_sha256"])

    def bind(key, path, digest):
        paths[key], hashes[key] = path, digest
        return _read(path, digest)

    report = bind("fit_report", SOURCE / "fit_ranks_report.json", FIT_REPORT)
    prior = bind("fit_plan", SOURCE / "run_plan.json", report["plan_sha256"])
    # Resolve the prior public lineage only: old private weights rotate after CI.
    lineage = prior["lineage_sha256"]
    if any(lineage[k] != v for k, v in plan["lineage_sha256"].items()):
        raise ValueError("source data or code differs from fit audit")
    for key, digest in lineage.items():
        if key.endswith(".py"):
            paths[key] = ROOT / "src" / key
        elif key.startswith("published/"):
            paths[key] = held.SOURCE / key.removeprefix("published/")
        elif key.startswith("held/"):
            paths[key] = fit.SOURCE / key.removeprefix("held/")
        else:
            continue
        hashes[key] = digest
    if _hashes(paths) != hashes:
        raise ValueError("prior public evidence differs")
    training = _read(paths["published/run_plan.json"], hashes["published/run_plan.json"])
    scores = _read(paths["held/run_plan.json"], hashes["held/run_plan.json"])
    pairs = _read(paths["published/paired_counts.json"], held.PAIRS)
    if (training != {**plan, "created_at_utc": training["created_at_utc"]}
            or hashes["published/leaf_report.json"] != held.REPORT or hashes["held/score_ranks_report.json"] != fit.REPORT
            or not report["input_hashes_unchanged"] or not report["fit_only"]
            or any(p["class_order"] != plan["class_order"] for p in (prior, scores, pairs))
            or plan["planned_fits"] != 4 or plan["rounds"] != 80
            or [p["split_seed"] for p in plan["partitions"]] != [100, 2026]):
        raise ValueError("training or audit contract changed")
    for part, recorded, score, item, pair in zip(plan["partitions"], prior["partitions"], scores["partitions"],
                                                report["completed_partitions"], pairs["partitions"], strict=True):
        seed = part["split_seed"]
        result = bind(f"fit_{seed}", SOURCE / f"split-{seed}.json", item["report_sha256"])
        fit_ids, _, counts = fit.fit_rows(data, part, plan["class_order"])
        held_result = _read(paths[f"held/split-{seed}.json"], hashes[f"held/split-{seed}.json"])
        axes = {robot: [cell["axes"] for cell in cells] for robot, cells in held_result["by_robot"].items()}
        if (not np.array_equal(indices[seed][0], fit_ids) or result["split_seed"] != seed
                or any(part[k] != v for desc in (recorded, score) for k, v in desc.items())
                or result["windows"] != len(fit_ids) or result["plan_sha256"] != report["plan_sha256"]
                or item["split_seed"] != seed or not item["stable_sort_verified"]
                or not item["confusion_matrices_verified"] or axes != pair["by_robot"]
                or pair["holdout_index_sha256"] != part["holdout_index_sha256"]):
            raise ValueError("fit or held membership changed")
        for robot, column in zip(part["fit_assets"], counts.T, strict=True):
            expected = {name: int(n) for name, n in zip(plan["class_order"], column) if n}
            if {k: v["windows"] for k, v in result["by_robot"][robot]["by_class"].items()} != expected:
                raise ValueError("fit support differs")
        key = f"published/split-{seed}/leaf_partition.json"
        baseline = _read(paths[key], hashes[key])["experiments"][CONTROL]
        leaf.verify_control(baseline, part)
        check_native(baseline["native_parameters"], CONTROL, 80, len(plan["class_order"]))
    paths["benchmark_min_child.py"] = Path(__file__).resolve()
    hashes["benchmark_min_child.py"] = file_sha256(paths["benchmark_min_child.py"])
    plan.update(schema=PLAN, lineage_sha256=hashes, modes=list(MODES), parameters=configurations(80),
                fit_batch_rows=4096, replay_threads=2, fit_weighted_counts=False)
    plan["metrics"].append("separate_fit_counts_and_ranks")
    plan["run_rule"]["transition_axes"] = list(MODES)
    return plan, paths, data, indices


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


def benchmark(data_dir: Path, output: Path):
    start = time.perf_counter()
    for directory in (data_dir, ROOT / "docs/experiments"):
        validate_output(directory, output, SERVING)
    plan, paths, data, indices = _prepare(data_dir)
    validate_output(data_dir, output, SERVING)
    if plan["planned_fits"] != 2 * len(plan["partitions"]):
        raise ValueError("incorrect fit budget")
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
    parser.add_argument("--output", type=Path, required=True)
    benchmark(**vars(parser.parse_args()))
