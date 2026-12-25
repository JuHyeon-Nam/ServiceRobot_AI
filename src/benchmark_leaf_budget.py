"""Fixed 63 vs 31 leaves on two previously recorded Training splits, no model selection."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import resource
import sys
import time

import lightgbm as lgb

import audit_holdout_runs as previous
import benchmark_extra_trees as reference
from audit_diagnosis_fit_runs import _hashes
from audit_robot_sensitivity import _read
from benchmark_centered import _fit, array_hash, spec_hash
from benchmark_diagnosis import validate_output, write_json
from benchmark_robot_weights import SCOPE
from pdm_runtime import make_feature_matrix_batched
from train_diagnosis import ROOT, file_sha256, record_event

RUNS = ROOT / "docs/experiments/diagnosis-holdout-runs-20261224"
RUN_DIGEST = "f2efc867a8bc57e9b5f0dadf426124796598b8c647b1df5fd7c1a7aac50a62d9"
CONTROL, CANDIDATE = MODES = ("control", "leaves31")
LIMITS = {CONTROL: 63, CANDIDATE: 31}
PLAN = "servicerobot.diagnosis.leaf_budget_plan.v1"
REPORT = "servicerobot.diagnosis.leaf_budget_report.v1"


def configurations(rounds):
    base = reference.configurations(rounds)[reference.CONTROL]
    if base["num_leaves"] != LIMITS[CONTROL] or base["max_depth"] != 8:
        raise ValueError("baseline tree settings changed")
    return {CONTROL: base, CANDIDATE: {**base, "num_leaves": LIMITS[CANDIDATE]}}


def check_native(params, mode, rounds, classes):
    reference.check_native(params, reference.CONTROL, rounds, classes)
    if params["num_leaves"] != LIMITS[mode] or params["max_depth"] != 8 or params["boosting"] != "gbdt":
        raise ValueError("native tree settings differ")


def verify_control(row, part):
    if (row["model_sha256"] != part["reference_model_sha256"]
            or spec_hash(row["holdout_metrics"]) != part["reference_flat_metrics_sha256"]
            or row["sample_weight_sha256"] != part["sample_weight_sha256"]):
        raise ValueError("control model, metrics or weights not reproduced")


def _prepare(data_dir):
    plan, paths, data, indices = reference._prepare(data_dir)
    expected = dict(plan["lineage_sha256"])

    def read(key, path, digest):
        paths[key], expected[key] = path, digest
        return _read(path, digest)

    # Use the published manifests, not private weights that rotate after verification.
    summary = read("runs_report", RUNS / "holdout_runs_report.json", RUN_DIGEST)
    runs = read("runs_plan", RUNS / "run_plan.json", summary["plan_sha256"])
    lineage = runs["lineage_sha256"]
    for key, digest in lineage.items():
        if key.endswith(".py"):
            paths[key] = ROOT / "src" / key
        elif key.endswith(".json") and not key.startswith("local/"):
            paths[key] = previous.SOURCE / key
        elif key not in paths:
            continue
        if expected.setdefault(key, digest) != digest:
            raise ValueError("source or dataset digest differs")
    old = _read(paths["run_plan.json"], lineage["run_plan.json"])
    report = _read(paths["weight_report.json"], previous.REPORT)
    pairs = _read(paths["paired_counts.json"], previous.PAIRS)
    configs = configurations(80)
    if (old["parameters"] != configs[CONTROL] or report["plan_sha256"] != lineage["run_plan.json"]
            or pairs["report_sha256"] != previous.REPORT or plan["planned_fits"] != 4
            or any(plan[k] != old[k] for k in ("rounds", "training_seed", "class_order", "feature_policy",
                                                "normal_ratio", "context_encoding", "data_kind"))
            or any(plan[k] != runs[k] for k in ("feature_policy", "class_order"))
            or [p["split_seed"] for p in plan["partitions"]] != list(reference.SPLIT_SEEDS)):
        raise ValueError("prior comparison differs")
    for part, prior, held, item, pair in zip(plan["partitions"], old["partitions"], runs["partitions"],
                                            summary["completed_partitions"], pairs["partitions"], strict=True):
        seed = part["split_seed"]
        key = f"split-{seed}/weight_partition.json"
        rows = _read(paths[key], lineage[key])["experiments"]
        verify_control(rows[CONTROL], part)
        prior_runs = read(f"runs_{seed}", RUNS / f"split-{seed}.json", item["report_sha256"])
        if (any(prior[k] != v for k, v in part.items()) or any(part[k] != v for k, v in held.items())
                or prior_runs["plan_sha256"] != summary["plan_sha256"] or not item["paired_counts_reproduced"]
                or seed != prior_runs["split_seed"] or seed != pair["split_seed"]
                or part["holdout_index_sha256"] != pair["holdout_index_sha256"]
                or part["sample_weight_sha256"] != prior["weight_sha256"][CONTROL]):
            raise ValueError("prior split, support or weight mismatch")
        for mode, row in rows.items():
            prefix = f"split-{seed}/{mode}/full."
            if (row["manifest_sha256"] != lineage[prefix + "json"]
                    or row["model_sha256"] != lineage[prefix + "lgb.txt"]):
                raise ValueError("previous model lineage differs")
    if _hashes(paths) != expected:
        raise ValueError("preflight inputs changed")
    paths["benchmark_leaf_budget.py"] = Path(__file__).resolve()
    expected["benchmark_leaf_budget.py"] = file_sha256(paths["benchmark_leaf_budget.py"])
    plan.update(schema=PLAN, parameters=configs, modes=list(MODES), lineage_sha256=expected,
                run_rule={**runs["rule"], "transition_axes": list(MODES)}, threshold_changed=False)
    plan["metrics"].extend(["fault_type_outcomes", "holdout_run_transitions"])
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
        print(f"configuration={mode} num_leaves={LIMITS[mode]}", flush=True)
        row = _fit(sub, features, data, names, part, indices, plan["feature_policy"], configs[mode])
        path = sub / "full.lgb.txt"
        if (row["parameters"] != configs[mode] or file_sha256(path) != row["model_sha256"]
                or row["actual_iterations"] != rounds or not row["reloaded_scores_match"]):
            raise ValueError("model or training budget differs")
        native = lgb.Booster(model_file=str(path)).params
        check_native(native, mode, rounds, len(names))
        if mode == CONTROL:
            verify_control(row, part)
        elif native != {**rows[CONTROL]["native_parameters"], "num_leaves": LIMITS[mode]}:
            raise ValueError("additional native parameter changed")
        rows[mode] = {**row, "native_parameters": native}
    path = folder / "leaf_partition.json"
    write_json(path, {"split_seed": part["split_seed"], "experiments": rows})
    return {"split_seed": part["split_seed"], "report_file": path.relative_to(folder.parent).as_posix(),
            "report_sha256": file_sha256(path), "only_num_leaves_changed": True,
            "control_model_reproduced": True, "control_metrics_reproduced": True,
            "macro_f1": {mode: row["holdout_metrics"]["macro_f1"] for mode, row in rows.items()}}


def benchmark(data_dir: Path, output: Path):
    start = time.perf_counter()
    for directory in (data_dir, ROOT / "docs/experiments"):
        validate_output(directory, output, previous.SERVING)
    plan, paths, data, indices = _prepare(data_dir)
    validate_output(data_dir, output, previous.SERVING)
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
        path_report = output / "leaf_report.json"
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
