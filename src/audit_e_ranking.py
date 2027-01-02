"""Check E-INF-E ranking on the unchanged December holdouts and models."""
import argparse
import csv
from pathlib import Path
import resource
import sys
import time

import lightgbm as lgb
import numpy as np
import scipy

import audit_e_runs as previous
from audit_diagnosis_fit_runs import _hashes
from audit_holdout_runs import SCOPE, SERVING, holdout
from audit_rare_rounds import _frame
from audit_robot_sensitivity import _read
from audit_run_weight_pairs import _check, paired_counts
from benchmark_diagnosis import validate_output, write_json
from benchmark_small_child import CONTROL, CANDIDATE, MODES
from diagnosis_e_ranking import COLUMNS, NEGATIVES, RULE, TARGET, robot_ranking
from diagnosis_rare_rounds import check_scores
from train_diagnosis import ROOT, file_sha256, record_event

SOURCE = ROOT / "docs/experiments/diagnosis-e-runs-20270101"
REPORT = "ca5d7d2d65ab82e3f896ea8ddea732989fe32d52389eb83afe9ad255a86f64b7"


def _prepare(data_dir, models, runs):
    prior, paths, data, times, prepared = previous._prepare(data_dir, models)
    hashes = dict(prior["lineage_sha256"])

    def evidence(name, digest):
        for prefix, folder in (("runs/", SOURCE), ("local_runs/", runs)):
            paths[prefix + name] = folder / name
            hashes[prefix + name] = digest
            _check(folder / name, digest)
        return _read(SOURCE / name, digest)

    report = evidence("e_runs_report.json", REPORT)
    if (evidence("run_plan.json", report["plan_sha256"]) != prior or not report["input_hashes_unchanged"]
            or any(report[k] != v for k, v in SCOPE.items())):
        raise ValueError("previous run contract differs")
    expected, roster = {}, {}
    for part, item in zip(prior["partitions"], report["completed_partitions"], strict=True):
        seed = part["split_seed"]
        name = f"split-{seed}.json"
        record = evidence(name, item["report_sha256"])
        if (seed != item["split_seed"] or record["split_seed"] != seed or name != item["report_file"]
                or record["plan_sha256"] != report["plan_sha256"]
                or not all(item[k] for k in ("metrics_verified", "window_pairs_verified", "runs_verified"))):
            raise ValueError("previous partition differs")
        expected[seed] = record
        roster[str(seed)] = sorted(record["by_actual"][TARGET]["by_robot"])
    for script in ("diagnosis_e_ranking.py", "audit_e_ranking.py"):
        paths[script] = ROOT / "src" / script
        hashes[script] = file_sha256(paths[script])
    if _hashes(paths) != hashes:
        raise ValueError("changed inputs")
    plan = {**prior, "schema": "servicerobot.diagnosis.e_ranking_plan.v1",
            "rule": RULE, "lineage_sha256": hashes, "robots": roster,
            "environment": {**prior["environment"], "scipy": scipy.__version__},
            "steps": ["reproduce_both_complete_holdouts", "rank_each_robot_without_thresholds"]}
    return plan, paths, data, times, prepared, expected


def rank_partition(plan, part, data, inputs):
    held, weights, rows, pair = inputs
    names = plan["class_order"]
    target = names.index(TARGET)
    robots = plan["robots"][str(part["split_seed"])]
    y, groups = data["y"][held], data["groups"][held]
    if (not np.array_equal(held, holdout(data, part)) or not robots
            or robots != np.unique(groups[y == target]).tolist()):
        raise ValueError("holdout or target roster changed")

    # The frozen replay checks all decisions, but deliberately doesn't export
    # scores. Re-score the selected robots and reconcile their exact class pairs.
    mask = np.isin(groups, robots)
    frame = _frame(data, held[mask], plan["feature_policy"])
    y, groups = y[mask], groups[mask]
    scores = {}
    for mode in MODES:
        _check(weights[mode], rows[mode]["model_sha256"])
        model = lgb.Booster(model_file=str(weights[mode]))
        raw = model.predict(frame, num_threads=plan["threads"])
        scores[mode] = check_scores(raw, len(y), len(names))

    result, evidence = {}, []
    for robot in robots:
        take = groups == robot
        labels = y[take]
        predicted = {m: scores[m][take].argmax(axis=1) for m in MODES}
        cells = paired_counts(labels, predicted[CONTROL], predicted[CANDIDATE], len(names))
        if cells != pair["by_robot"][robot]:
            raise ValueError("robot prediction pairs changed")
        # Count original class runs, never merge unlike negatives into a run.
        supports = pair["runs"]["by_robot"][robot]["by_class"]
        if any(int((labels == i).sum()) != supports.get(name, {}).get("windows", 0)
               for i, name in enumerate(names)):
            raise ValueError("run support changed")
        positives = supports[TARGET]
        comparisons = {}
        for key in NEGATIVES:
            negatives = [v for k, v in supports.items() if k != TARGET and (key == "rest" or k == key)]
            comparisons[key] = {"positive_runs": positives["runs"],
                                "negative_runs": sum(v["runs"] for v in negatives)}
        for mode in MODES:
            metrics, blocks = robot_ranking(labels, scores[mode][take, target], names)
            for key in NEGATIVES:
                comparisons[key][mode] = metrics[key]
            evidence.extend([robot, mode, *row] for row in blocks)
        result[robot] = {"comparisons": comparisons, "correct_type_windows": {
            m: int(((labels == target) & (predicted[m] == target)).sum()) for m in MODES}}
    return result, evidence


def audit(data_dir: Path, models: Path, runs: Path, output: Path):
    started = time.perf_counter()
    for source in (data_dir, models, runs, ROOT / "docs/experiments"):
        validate_output(source, output, SERVING)
    plan, paths, data, times, prepared, expected = _prepare(data_dir, models, runs)
    validate_output(data_dir, output, SERVING)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "run_plan.json"
    write_json(path, plan)
    digest = file_sha256(path)
    record_event(output, "audit_started", plan_sha256=digest)

    def verify():
        if _read(path, digest) != plan or _hashes(paths) != plan["lineage_sha256"]:
            raise ValueError("plan or inputs changed")

    completed = []
    try:
        verify()
        for part in plan["partitions"]:
            seed = part["split_seed"]
            prior = expected[seed]
            replay = previous.replay(plan, part, data, times, prepared[seed])
            if {**replay, "split_seed": seed, "plan_sha256": prior["plan_sha256"]} != prior:
                raise ValueError("previous E run histogram differs")
            record_event(output, "holdout_verified", split_seed=seed,
                         windows=replay["holdout_windows"], runs=replay["holdout_runs"])
            print(f"split={seed} verified={replay['holdout_windows']} windows {replay['holdout_runs']} runs",
                  flush=True)
        verify()
        for part in plan["partitions"]:
            seed = part["split_seed"]
            results, blocks = rank_partition(plan, part, data, prepared[seed])
            verify()
            csv_path = output / f"blocks-{seed}.csv"
            with csv_path.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(COLUMNS)
                writer.writerows(blocks)
            target = output / f"split-{seed}.json"
            write_json(target, {"plan_sha256": digest, "split_seed": seed, "by_robot": results,
                                "blocks_file": csv_path.name, "blocks_sha256": file_sha256(csv_path)})
            item = {"split_seed": seed, "report_file": target.name, "report_sha256": file_sha256(target),
                    "holdout_verified": True, "paired_runs_verified": True, "block_rows": len(blocks)}
            completed.append(item)
            record_event(output, "partition_completed", **item)
            print(f"split={seed} robots={len(results)} compressed_blocks={len(blocks)}", flush=True)
        verify()
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = {"schema": "servicerobot.diagnosis.e_ranking_report.v1", **SCOPE,
                  "plan_sha256": digest, "completed_partitions": completed, "input_hashes_unchanged": True,
                  "resources": {"elapsed_seconds": round(time.perf_counter() - started, 4), "platform": sys.platform,
                                "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024}}
        target = output / "e_ranking_report.json"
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
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    audit(**vars(parser.parse_args()))
