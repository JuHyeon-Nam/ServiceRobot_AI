"""Replay the frozen min-child comparison; no fitting or round selection."""
import argparse
from pathlib import Path
import resource
import sys
import time

import lightgbm as lgb
import numpy as np
from sklearn.metrics import confusion_matrix

import benchmark_min_child as train
from audit_fit_ranks import fit_rows
from audit_holdout_runs import holdout
from audit_leaf_pairs import tree_sizes
from audit_robot_sensitivity import _read
from audit_run_weight_pairs import _check
from benchmark_centered import policy_frame
from benchmark_diagnosis import validate_output, write_json
from benchmark_min_child import MODES, CONTROL, CANDIDATE
from diagnosis_rare_rounds import TARGET, RULE, check_scores, trajectory
from pdm_runtime import make_feature_matrix_batched
from train_diagnosis import ROOT, file_sha256, record_event

SOURCE = ROOT / "docs/experiments/diagnosis-min-child-20261228"
REPORT = "8f1b8bc2750ca9930511025e33467ddff87bb35980ef22994a880d5be7332703"
PAIRS = "1b5eaf74153fe5afe7ef3795cfc0ce3f56e6c6e3fab132a94798a0055068d801"
SCOPE = {**train.SCOPE, "new_fits": 0, "round_selection": False, "threshold_changed": False}


def restore(path, row, mode, plan, part, sizes):
    rounds, names = plan["rounds"], plan["class_order"]
    if (row["parameters"] != plan["parameters"][mode] or row["class_order"] != names
            or row["feature_policy"] != plan["feature_policy"] or not row["reloaded_scores_match"]
            or row["actual_iterations"] != rounds or row["model_file"] != path.name
            or any(row[k] != part[k] for k in ("fit_index_sha256", "fit_labels_sha256", "sample_weight_sha256"))):
        raise ValueError("training contract differs")
    _check(path, row["model_sha256"])
    model = lgb.Booster(model_file=str(path))
    train.check_native(model.params, mode, rounds, len(names))
    if (model.params != row["native_parameters"] or model.current_iteration() != rounds
            or model.num_feature() != 249 or model.num_model_per_iteration() != len(names)
            or tree_sizes(model, CONTROL, rounds * len(names)) != sizes):
        raise ValueError("saved model differs")
    return model


def _prepare(data_dir, models):
    expected, paths, data, indices = train._prepare(data_dir)
    hashes = dict(expected["lineage_sha256"])

    def evidence(name, digest):
        for label, base in (("public/", SOURCE), ("local/", models)):
            key = label + name
            paths[key], hashes[key] = base / name, digest
            _check(paths[key], digest)
        return _read(SOURCE / name, digest)

    report = evidence("child_report.json", REPORT)
    plan = evidence("run_plan.json", report["plan_sha256"])
    paired = evidence("paired_counts.json", PAIRS)
    names = plan["class_order"]
    if (plan != {**expected, "created_at_utc": plan["created_at_utc"]}
            or report["completed_fits"] != 4 or not report["input_hashes_unchanged"]
            or paired["report_sha256"] != REPORT or paired["class_order"] != names
            or paired["columns"] != ["actual", *MODES, "windows"] or plan["rounds"] != 80
            or any(obj[k] != v for obj in (report, plan, paired) for k, v in train.SCOPE.items())):
        raise ValueError("unexpected min-child experiment")
    prepared = {}
    for part, item, pair in zip(plan["partitions"], report["completed_partitions"], paired["partitions"], strict=True):
        seed = part["split_seed"]
        sub = f"split-{seed}"
        child = evidence(f"{sub}/child_partition.json", item["report_sha256"])
        rows = child["experiments"]
        fit = fit_rows(data, part, names)[0]
        held = holdout(data, part)
        if (any(obj["split_seed"] != seed for obj in (pair, child, item))
                or pair["holdout_index_sha256"] != part["holdout_index_sha256"]
                or not np.array_equal(indices[seed][0], fit) or not np.array_equal(indices[seed][1], held)
                or not item["only_min_data_in_leaf_changed"] or not pair["both_metrics_reproduced"]
                or not pair["control_fit_reproduced"] or set(rows) != set(MODES)
                or rows[CANDIDATE]["native_parameters"] != {
                    **rows[CONTROL]["native_parameters"], "min_data_in_leaf": train.LIMITS[CANDIDATE]}):
            raise ValueError("split or native configuration differs")
        train.leaf.verify_control(rows[CONTROL], part)
        boosters = {}
        for mode in MODES:
            row = rows[mode]
            manifest = evidence(f"{sub}/{mode}/full.json", row["manifest_sha256"])
            if any(row[k] != v for k, v in manifest.items()):
                raise ValueError("manifest differs")
            key = f"{sub}/{mode}/full.lgb.txt"
            paths[key], hashes[key] = models / key, row["model_sha256"]
            boosters[mode] = restore(paths[key], row, mode, plan, part, pair["tree_sizes"][mode])
        prepared[seed] = ({"fit": fit, "holdout": held}, boosters, pair, rows)
    for script in ("audit_min_child.py", "audit_rare_rounds.py", "diagnosis_rare_rounds.py"):
        paths[script] = ROOT / "src" / script
        hashes[script] = paired["script_sha256"] if script == "audit_min_child.py" else file_sha256(paths[script])
    if train._hashes(paths) != hashes:
        raise ValueError("changed replay inputs")
    audit_plan = {"schema": "servicerobot.diagnosis.rare_rounds_plan.v1", **SCOPE,
                  "lineage_sha256": hashes, "rule": RULE, "modes": list(MODES),
                  "data_kind": plan["data_kind"], "environment": plan["environment"], "class_order": names,
                  "feature_policy": plan["feature_policy"], "batch_rows": plan["fit_batch_rows"],
                  "threads": plan["replay_threads"], "rounds": plan["rounds"], "partitions": plan["partitions"]}
    return audit_plan, paths, data, prepared


def _frame(data, ids, policy):
    features = make_feature_matrix_batched(data["X"][ids], data["S"][ids])
    return policy_frame(features, np.arange(len(ids)), policy)


def replay(plan, data, ids, models, reference, matrices):
    """Check all windows before restricting intermediate rounds to the union."""
    names = plan["class_order"]
    n, target = len(names), names.index(TARGET)
    batch, threads = plan["batch_rows"], plan["threads"]
    y = data["y"][ids]
    robots, codes = np.unique(data["groups"][ids], return_inverse=True)
    if set(reference) != set(robots) or set(models) != set(MODES):
        raise ValueError("unexpected robots or models")
    cube = np.zeros((len(robots), n, n, n), dtype=np.int64)
    pred = {mode: np.empty(len(ids), dtype=np.int64) for mode in MODES}
    for start in range(0, len(ids), batch):
        chunk = slice(start, start + batch)
        frame = _frame(data, ids[chunk], plan["feature_policy"])
        for mode, model in models.items():
            scores = model.predict(frame, num_iteration=plan["rounds"], num_threads=threads)
            pred[mode][chunk] = check_scores(scores, len(frame), n).argmax(1)
        np.add.at(cube, (codes[chunk], y[chunk], pred[CONTROL][chunk], pred[CANDIDATE][chunk]), 1)
    for robot, counts in zip(robots, cube, strict=True):
        cells = [[int(a), int(b), int(c), int(counts[a, b, c])] for a, b, c in np.argwhere(counts)]
        if cells != reference[robot]:
            raise ValueError("robot prediction pairs differ")
    for mode in MODES:
        cm = confusion_matrix(y, pred[mode], labels=np.arange(n))
        if cm.tolist() != matrices[mode]:
            raise ValueError("full confusion matrix differs")

    actual = y == target
    called = (pred[CONTROL] == target) | (pred[CANDIDATE] == target)
    selected = actual | called
    if not selected.any():
        raise ValueError("empty target union")
    frame = _frame(data, ids[selected], plan["feature_policy"])
    spans = {mode: trajectory(model, frame, y[selected], robots[codes[selected]], pred[mode][selected],
                              rounds=plan["rounds"], classes=n, threads=threads)
             for mode, model in models.items()}
    return {"rows": len(ids), "robots": len(robots), "verified_pairs": int(np.count_nonzero(cube)),
            "full_matrices_verified": True, "actual_target": int(actual.sum()), "called_by_either": int(called.sum()),
            "intersection": int((actual & called).sum()), "union": int(selected.sum()), "by_mode": spans}


def audit(data_dir: Path, models: Path, output: Path):
    started = time.perf_counter()
    for source in (data_dir, models, ROOT / "docs/experiments"):
        validate_output(source, output, train.SERVING)
    plan, paths, data, prepared = _prepare(data_dir, models)
    validate_output(data_dir, output, train.SERVING)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "run_plan.json"
    write_json(path, plan)
    digest = file_sha256(path)
    record_event(output, "audit_started", plan_sha256=digest)

    def verify():
        if _read(path, digest) != plan or train._hashes(paths) != plan["lineage_sha256"]:
            raise ValueError("plan or inputs changed during replay")

    completed = []
    try:
        verify()
        for part in plan["partitions"]:
            seed = part["split_seed"]
            indices, boosters, pair, rows = prepared[seed]
            result = {"plan_sha256": digest, "split_seed": seed}
            for scope, ids in indices.items():
                if scope == "fit":
                    reference = {r: v["paired_counts"] for r, v in pair["fit"]["by_robot"].items()}
                    matrices = pair["fit"]["confusion_matrix"]
                else:
                    reference = pair["by_robot"]
                    matrices = {m: rows[m]["holdout_metrics"]["confusion_matrix"] for m in MODES}
                cell = replay(plan, data, ids, boosters, reference, matrices)
                result[scope] = cell
                print(f"split={seed} scope={scope} rows={cell['rows']} pairs={cell['verified_pairs']} "
                      f"actual={cell['actual_target']} called={cell['called_by_either']} union={cell['union']}",
                      flush=True)
            verify()
            target = output / f"split-{seed}.json"
            write_json(target, result)
            item = {"split_seed": seed, "report_file": target.name, "report_sha256": file_sha256(target),
                    "raw_prefixes_verified": True, "full_robot_pairs_verified": True}
            completed.append(item)
            record_event(output, "partition_completed", **item)
        verify()
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = {"schema": "servicerobot.diagnosis.rare_rounds_report.v1", **SCOPE,
                  "plan_sha256": digest, "input_hashes_unchanged": True, "completed_partitions": completed,
                  "resources": {"elapsed_seconds": round(time.perf_counter() - started, 4), "platform": sys.platform,
                                "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024}}
        target = output / "rare_rounds_report.json"
        write_json(target, report)
        record_event(output, "audit_completed", report_sha256=file_sha256(target))
        return report
    except Exception as error:
        record_event(output, "audit_failed", error_type=type(error).__name__, detail=str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    audit(**vars(parser.parse_args()))
