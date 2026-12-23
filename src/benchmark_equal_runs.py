"""One frozen Training comparison: equal mass per run, preserving robot/class totals."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import resource
import sys
import time

import lightgbm as lgb
import numpy as np

import audit_run_ranks as ranks
import benchmark_extra_trees as reference
from audit_diagnosis_fit_runs import _hashes
from audit_diagnosis_temporal import load_descriptors
from audit_robot_sensitivity import _read
from benchmark_centered import _fit, array_hash, spec_hash
from benchmark_diagnosis import validate_output, write_json
from benchmark_robot_weights import SCOPE
from diagnosis_equal_runs import CANDIDATE, CONTROL, MODES, POLICY, equal_run_weights
from pdm_runtime import make_feature_matrix_batched
from train_diagnosis import ROOT, file_sha256, record_event

TREES = ROOT / "docs/experiments/diagnosis-extra-trees-20261221"
RUNS = ROOT / "docs/experiments/diagnosis-run-ranks-20261222"
TREE_HASH = "8fc875ec2fa8454fd82aab6ce84aa2a80c17a54bdd65e487893afd74c1d1b212"
RUN_HASH = "83fae96643cc52a5f1906211a90c456fb683c4c6dd0ba294ae3aee6656bf9b5a"


def _evidence(paths, folder, name, digest, partition):
    paths[name] = folder / name
    report = _read(paths[name], digest)
    paths[name + "_plan"] = folder / "run_plan.json"
    plan = _read(paths[name + "_plan"], report["plan_sha256"])
    if (not report["input_hashes_unchanged"] or not report["diagnostic_only"]
            or [v["split_seed"] for v in report["completed_partitions"]] != list(reference.SPLIT_SEEDS)):
        raise ValueError("incomplete reference")
    for item in report["completed_partitions"]:
        seed = item["split_seed"]
        path = folder / partition.format(seed)
        child = _read(path, item["report_sha256"])
        paths[f"{name}_{seed}"] = path
        if child["split_seed"] != seed or (folder == RUNS and child["plan_sha256"] != report["plan_sha256"]):
            raise ValueError("wrong recorded partition")
        if folder == TREES:
            row = child["experiments"][CONTROL]
            part = next(p for p in plan["partitions"] if p["split_seed"] == seed)
            manifest = path.parent / CONTROL / "full.json"
            saved = _read(manifest, row["manifest_sha256"])
            paths[f"tree_manifest_{seed}"] = manifest
            if (not item["control_model_reproduced"] or not item["control_metrics_reproduced"]
                    or any(row[k] != v for k, v in saved.items())
                    or row["model_sha256"] != part["reference_model_sha256"]
                    or spec_hash(row["holdout_metrics"]) != part["reference_flat_metrics_sha256"]
                    or row["sample_weight_sha256"] != part["sample_weight_sha256"]):
                raise ValueError("prior control not reproducible")
    return plan


def _weight_partition(data, times, names, part, indices, frozen, recorded):
    fit, held, base = indices
    if (any(part[k] != frozen[k] for k in part.keys() & frozen.keys())
            or array_hash(base, "<f8") != part["sample_weight_sha256"]):
        raise ValueError("reference fit or base weights differ")
    adjusted, audit = equal_run_weights(data["y"][fit], data["groups"][fit], times[fit], names, base, fit)
    if any(audit[k] != frozen[k] for k in ("fit_cells", "fit_runs", "ordered_index_sha256", "lengths_sha256")):
        raise ValueError("ordered layout differs from run audit")
    def histograms(table):
        return {(r, k): v["length_counts"] for k, item in table.items() for r, v in item["per_robot"].items()}
    if histograms(audit["by_class"]) != histograms(recorded["fit_contributions"]):
        raise ValueError("length distributions differ from weight reference")
    weights = {CONTROL: base, CANDIDATE: adjusted}
    hashes = {m: array_hash(w, "<f8") for m, w in weights.items()}
    return {**part, "weight_sha256": hashes, "weight_audit": audit}, (fit, held, weights)


def _prepare(data_dir):
    plan, paths, data, indices = reference._prepare(data_dir)
    more, _, parent, _ = ranks._inputs(data_dir)
    paths.update(more)
    old = _evidence(paths, TREES, "tree_report.json", TREE_HASH, "split-{}/tree_partition.json")
    runs = _evidence(paths, RUNS, "run_ranks_report.json", RUN_HASH, "split-{}.json")
    paths.update({k: ROOT / "src" / k for k in ("benchmark_equal_runs.py", "diagnosis_equal_runs.py")})
    hashes = _hashes(paths)
    if (any(hashes[k] != v for prior in (old, runs) for k, v in prior["lineage_sha256"].items())
            or any(plan[k] != v for k, v in old.items() if k not in ("created_at_utc", "environment"))
            or plan["class_order"] != runs["class_order"] or runs["max_gap_ns"] != POLICY["max_gap_ns"]):
        raise ValueError("reference inputs, code or configuration changed")
    rows, _, _ = load_descriptors(paths["training_windows"])
    if any(not np.array_equal(rows[key], data[key]) for key in ("y", "groups")):
        raise ValueError("changed descriptors")
    parts = []
    for part, frozen, recorded in zip(plan["partitions"], runs["partitions"], parent["partitions"], strict=True):
        seed = part["split_seed"]
        updated, indices[seed] = _weight_partition(data, rows["target_times"], plan["class_order"], part,
                                                   indices[seed], frozen, recorded)
        parts.append(updated)
    plan.update(schema="servicerobot.diagnosis.equal_runs_plan.v1", created_at_utc=datetime.now(timezone.utc).isoformat(),
                parameters=plan["parameters"][CONTROL], partitions=parts, lineage_sha256=hashes,
                weight_source="fit_only", modes=list(MODES), candidate_policy=POLICY)
    return plan, paths, data, indices


def _compare(folder, plan, part, data, features, indices):
    fit, held, weights = indices
    params, names = plan["parameters"], plan["class_order"]
    if (params != reference.configurations(plan["rounds"])[CONTROL] or plan["candidate_policy"] != POLICY
            or array_hash(held) != part["holdout_index_sha256"]
            or array_hash(data["y"][held]) != part["holdout_labels_sha256"]
            or any(array_hash(weights[m], "<f8") != part["weight_sha256"][m] for m in MODES)):
        raise ValueError("settings, weights or holdout changed")
    rows = {}
    for mode in MODES:
        sub = folder / mode
        sub.mkdir()
        print(f"configuration={mode}", flush=True)
        spec = {**part, "sample_weight_sha256": part["weight_sha256"][mode]}
        row = _fit(sub, features, data, names, spec, (fit, held, weights[mode]), plan["feature_policy"], params)
        path = sub / "full.lgb.txt"
        native = lgb.Booster(model_file=str(path)).params
        reference.check_native(native, CONTROL, plan["rounds"], len(names))
        if (file_sha256(path) != row["model_sha256"] or not row["reloaded_scores_match"]
                or row["parameters"] != params or row["actual_iterations"] != plan["rounds"]):
            raise ValueError("unexpected fitted artifact")
        if mode == CONTROL and (row["model_sha256"] != part["reference_model_sha256"]
                                or spec_hash(row["holdout_metrics"]) != part["reference_flat_metrics_sha256"]):
            raise ValueError("control does not reproduce prior model and metrics")
        rows[mode] = {**row, "native_parameters": native}
    if rows[CONTROL]["native_parameters"] != rows[CANDIDATE]["native_parameters"]:
        raise ValueError("native settings changed")
    path = folder / "weight_partition.json"
    write_json(path, {"split_seed": part["split_seed"], "experiments": rows})
    return {"split_seed": part["split_seed"], "report_file": path.relative_to(folder.parent).as_posix(),
            "report_sha256": file_sha256(path), "same_native_settings": True, "control_model_reproduced": True,
            "control_metrics_reproduced": True,
            "macro_f1": {m: rows[m]["holdout_metrics"]["macro_f1"] for m in MODES}}


def benchmark(data_dir: Path, output: Path):
    start = time.perf_counter()
    for source in (data_dir, TREES, RUNS, reference.SOURCE, ranks.RANKS, ranks.source.RUNS):
        validate_output(source, output, reference.source.SERVING)
    plan, paths, data, indices = _prepare(data_dir)
    validate_output(data_dir, output, reference.source.SERVING)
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
        report = {"schema": "servicerobot.diagnosis.equal_runs_report.v1", **SCOPE, "plan_sha256": digest,
                  "completed_at_utc": datetime.now(timezone.utc).isoformat(), "input_hashes_unchanged": True,
                  "completed_fits": 2 * len(completed), "completed_partitions": completed,
                  "resources": {"loop_seconds": round(time.perf_counter() - loop, 4),
                                "elapsed_seconds": round(time.perf_counter() - start, 4),
                                "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
                                "platform": sys.platform},
                  "limitations": ["reused_training_holdouts_not_independent_or_pooled",
                                  "insufficient_rare_class_support", "legacy_frozen_vocabulary",
                                  "short_runs_can_dominate", "runs_not_physical_events"]}
        write_json(output / "weight_report.json", report)
        record_event(output, "run_completed", report_sha256=file_sha256(output / "weight_report.json"))
        return report
    except Exception as error:
        record_event(output, "run_failed", error_type=type(error).__name__, detail=str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    benchmark(**vars(parser.parse_args()))
