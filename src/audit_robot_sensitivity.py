"""Audit fixed Training holdouts from published paired counts, without loading model weights."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

from benchmark_centered import spec_hash
from benchmark_diagnosis import validate_output, write_json
from benchmark_hierarchy import SPLIT_SEEDS
from benchmark_robot_weights import SCOPE
from diagnosis_evaluation import _classification_evidence
from diagnosis_robot_sensitivity import paired_cube, sensitivity
from diagnosis_run_weights import ADJUSTED, BASE
from train_diagnosis import ROOT, file_sha256, record_event

SOURCE = ROOT / "docs/experiments/diagnosis-run-weights-20261218"
REPORT = "b927263d21a45fa0e06289150fbd5d8d9256cfc015a42a01db4298191b9e4a7a"
PAIRS = "3e19901bb1ba76fafb9304acaa304acd961c06e5dcf11f5e304f6c0dfe4ae44e"
MODES = (BASE, ADJUSTED)


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _read(path, expected):
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise ValueError(f"expected regular input: {path.name}")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"input digest mismatch: {path.name}")
    return json.loads(raw, object_pairs_hook=_unique)


def _check_matrix(matrix, recorded):
    cells = recorded["confusion_matrix"]
    if (matrix.tolist() != cells or any(type(n) is not int for row in cells for n in row)
            or int(matrix.sum()) != recorded["rows"]):
        raise ValueError("paired marginal or row count differs from confusion matrix")


def verify_partition(plan, part, pair, child, manifests):
    names, robots = plan["class_order"], part["holdout_assets"]
    if (pair["split_seed"] != part["split_seed"] or child["split_seed"] != part["split_seed"]
            or pair["holdout_index_sha256"] != part["holdout_index_sha256"]
            or not pair["both_metrics_reproduced"] or len(set(robots)) != 5 or len(robots) != 5
            or set(robots) != set(pair["by_robot"]) or set(robots) & set(part["fit_assets"])
            or set(child["experiments"]) != set(MODES)):
        raise ValueError("unexpected split or holdout membership")
    cubes = {}
    for mode, axis in ((BASE, 2), (ADJUSTED, 1)):
        row = child["experiments"][mode]
        metrics = row["holdout_metrics"]
        analysis = metrics["asset_error_analysis"]
        evidence, errors = _classification_evidence(metrics)
        if (errors or evidence["rows"] != part["holdout_rows"] or list(evidence["class_order"]) != names
                or row["class_order"] != names or analysis["class_order"] != names
                or set(analysis["per_asset"]) != set(robots) or analysis["used_for_selection"]
                or not row["reloaded_scores_match"] or row["parameters"] != plan["parameters"]
                or row["feature_policy"] != plan["feature_policy"]
                or row["sample_weight_sha256"] != part["weight_sha256"][mode]
                or row["weight_policy_sha256"] != plan["weight_policy_sha256"][mode]
                or any(row[k] != part[k] for k in ("fit_index_sha256", "fit_labels_sha256"))
                or any(row[k] != v for k, v in manifests[mode].items())):
            raise ValueError("model manifest, class order or metric contract mismatch")
        for robot in robots:
            summary = analysis["per_asset"][robot]
            if mode == BASE:
                cubes[robot] = paired_cube(pair["by_robot"][robot], len(names), summary["rows"])
            _check_matrix(cubes[robot].sum(axis), summary)
        overall = sum(cubes.values()).sum(axis)
        _check_matrix(overall, analysis["overall"])
        _check_matrix(overall, metrics)
    return cubes


def load_inputs(source):
    report = _read(source / "weight_report.json", REPORT)
    pairs = _read(source / "paired_counts.json", PAIRS)
    plan = _read(source / "run_plan.json", report["plan_sha256"])
    if (pairs["report_sha256"] != REPORT or pairs["columns"] != ["actual", *MODES, "windows"]
            or pairs["class_order"] != plan["class_order"] or len(plan["class_order"]) != 9
            or report["completed_fits"] != 4 or not report["input_hashes_unchanged"]
            or any(obj[k] != v for obj in (report, pairs, plan) for k, v in SCOPE.items())
            or any([r["split_seed"] for r in seq] != list(SPLIT_SEEDS) for seq in
                   (plan["partitions"], pairs["partitions"], report["completed_partitions"]))):
        raise ValueError("unexpected paired audit scope")
    scripts = {k: v for k, v in plan["lineage_sha256"].items() if k.endswith(".py")}
    scripts["audit_run_weight_pairs.py"] = pairs["script_sha256"]
    for name, digest in scripts.items():
        if file_sha256(ROOT / "src" / name) != digest:
            raise ValueError(f"source changed since recorded experiment: {name}")
    partitions = {}
    for part, pair, item in zip(plan["partitions"], pairs["partitions"], report["completed_partitions"], strict=True):
        seed = part["split_seed"]
        folder = source / f"split-{seed}"
        child = _read(folder / "weight_partition.json", item["report_sha256"])
        manifests = {mode: _read(folder / mode / "full.json", child["experiments"][mode]["manifest_sha256"])
                     for mode in MODES}
        if (item["report_file"] != f"split-{seed}/weight_partition.json" or not item["full_model_reproduced"]
                or not item["full_metrics_reproduced"] or manifests[BASE]["model_sha256"] != part["reference_model_sha256"]
                or spec_hash(child["experiments"][BASE]["holdout_metrics"]) != part["reference_flat_metrics_sha256"]):
            raise ValueError("control or split evidence differs")
        partitions[seed] = verify_partition(plan, part, pair, child, manifests)
    return plan["class_order"], partitions, report["plan_sha256"]


def audit(output: Path):
    started = time.perf_counter()
    validate_output(SOURCE, output, ROOT / "data/processed")
    names, partitions, digest = load_inputs(SOURCE)
    scripts = {name: file_sha256(ROOT / "src" / name)
               for name in ("audit_robot_sensitivity.py", "diagnosis_robot_sensitivity.py")}
    output.mkdir(parents=True, exist_ok=False)
    plan = {"schema": "servicerobot.diagnosis.robot_sensitivity_plan.v1", **SCOPE,
            "source_sha256": {"weight_report.json": REPORT, "paired_counts.json": PAIRS, "run_plan.json": digest},
            "code_sha256": scripts, "class_order": names, "control": BASE, "candidate": ADJUSTED,
            "delta": "candidate_minus_control_before_rounding", "sign_reversal": "strict_opposite_nonzero_signs",
            "macro_f1": "fixed_nine_labels_zero_division_0", "undefined_alarm_and_miss_rates": None,
            "exclusions": [{"split_seed": k, "one_at_a_time": sorted(v)} for k, v in partitions.items()],
            "unit": "retained_target_windows_not_independent_faults", "refit": False, "pooled": False}
    write_json(output / "run_plan.json", plan)
    plan_hash = file_sha256(output / "run_plan.json")
    record_event(output, "audit_started", plan_sha256=plan_hash)
    completed = []
    try:
        for seed, cubes in partitions.items():
            path = output / f"split-{seed}.json"
            result = sensitivity(cubes, names)
            write_json(path, {"split_seed": seed, "plan_sha256": plan_hash, **result})
            item = {"split_seed": seed, "report_file": path.name, "report_sha256": file_sha256(path),
                    "holdout_rows": result["full"]["rows"], "exclusions": len(result["exclude_one"])}
            completed.append(item)
            record_event(output, "partition_completed", **item)
            print(f"split={seed} rows={item['holdout_rows']} exclusions={item['exclusions']}", flush=True)
        if file_sha256(output / "run_plan.json") != plan_hash:
            raise ValueError("audit plan changed")
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = {"schema": "servicerobot.diagnosis.robot_sensitivity.v1", **SCOPE,
                  "plan_sha256": plan_hash, "completed_partitions": completed,
                  "resources": {"elapsed_seconds": round(time.perf_counter() - started, 6), "platform": sys.platform,
                                "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024},
                  "limitations": ["observed_sensitivity_not_independent_cv_or_significance",
                                  "class_support_can_disappear_after_exclusion", "reused_training_holdouts"]}
        write_json(output / "sensitivity_report.json", report)
        record_event(output, "audit_completed", report_sha256=file_sha256(output / "sensitivity_report.json"))
        return report
    except Exception as error:
        record_event(output, "audit_failed", error_type=type(error).__name__)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    audit(parser.parse_args().output)
