"""Reconcile public run-weight and paired evidence without sensors or native model files."""
from datetime import datetime
import hashlib
import json
from math import sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from benchmark_centered import spec_hash
from diagnosis_evaluation import _classification_evidence
from diagnosis_run_weights import BASE, ADJUSTED, POLICY

EXP = ROOT / "docs/experiments"
CURRENT = EXP / "diagnosis-run-weights-20261218"
PREVIOUS = EXP / "diagnosis-robot-weights-20261216"
AUDIT = EXP / "diagnosis-fit-runs-20261217"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def events(folder):
    return [json.loads(line) for line in (folder / "training_events.jsonl").read_bytes().splitlines()]


def test_predeclared_inputs_and_reference_chain():
    plan, old, audit = (read(p / "run_plan.json") for p in (CURRENT, PREVIOUS, AUDIT))
    report, pairs = read(CURRENT / "weight_report.json"), read(CURRENT / "paired_counts.json")
    for obj in (plan, report, pairs):
        assert obj["diagnostic_only"] and not any(obj[k] for k in (
            "automatic_selection", "automatic_promotion", "official_validation_evaluated", "operating_model_evaluated"))
    assert report["input_hashes_unchanged"] and report["completed_fits"] == plan["planned_fits"] == 4
    assert report["resources"]["elapsed_seconds"] >= report["resources"]["loop_seconds"] > 0
    assert report["resources"]["process_peak_rss_bytes"] > 0
    assert report["plan_sha256"] == sha(CURRENT / "run_plan.json")
    assert pairs["report_sha256"] == sha(CURRENT / "weight_report.json")
    assert pairs["columns"] == ["actual", BASE, ADJUSTED, "windows"]
    assert pairs["class_order"] == audit["class_order"] == plan["class_order"]
    assert plan["data_kind"] == "aihub_recorded" and plan["reused_training_holdouts"]
    assert not any(plan[k] for k in ("fit_eval_set", "early_stopping", "window_or_label_changed", "policy_or_seed_search"))
    assert plan["parameters"] == old["parameters"] and plan["rounds"] == 80 and plan["training_seed"] == 42
    assert plan["feature_policy"] == old["feature_policy"] and plan["normal_ratio"] is None
    assert plan["feature_policy_sha256"] == spec_hash(plan["feature_policy"])
    assert plan["rule"] == audit["rule"]
    assert plan["weight_policies"] == {BASE: old["weight_policies"][BASE],
                                       ADJUSTED: {**POLICY, "rule_sha256": spec_hash(audit["rule"])}}
    assert plan["weight_policy_sha256"] == {k: spec_hash(v) for k, v in plan["weight_policies"].items()}
    hashes = plan["lineage_sha256"]
    assert all(hashes[k] == v for k, v in audit["lineage_sha256"].items())
    assert hashes["audit_report"] == sha(AUDIT / "fit_runs_report.json")
    assert hashes["audit_plan"] == sha(AUDIT / "run_plan.json")
    for key in ("training_windows", "dataset_metadata", "serving_dataset_metadata", "serving_model_metadata"):
        assert hashes[key] == old["lineage_sha256"][key]
    for rows in (plan["partitions"], report["completed_partitions"], pairs["partitions"]):
        assert [r["split_seed"] for r in rows] == [100, 2026]
    for part, ref, checked in zip(plan["partitions"], old["partitions"], audit["partitions"]):
        seed = part["split_seed"]
        assert hashes[f"audit_split_{seed}"] == sha(AUDIT / f"split-{seed}.json")
        assert hashes[f"manifest_{seed}"] == sha(PREVIOUS / f"split-{seed}" / BASE / "full.json")
        assert all(part[k] == v for k, v in checked.items())
        assert all(part[k] == ref[k] for k in ("holdout_rows", "holdout_index_sha256", "holdout_assets",
                                               "reference_model_sha256", "reference_flat_metrics_sha256"))
        assert not ref["holdout_support"]["sufficient_support"]
        assert part["fit_rows"] + part["holdout_rows"] == 807665
        assert not set(part["fit_assets"]) & set(part["holdout_assets"])
        assert part["changed"] and part["weight_sha256"][BASE] == ref["sample_weight_sha256"]
        assert part["weight_sha256"][ADJUSTED] != ref["sample_weight_sha256"]


def test_reconstruct_cell_and_class_mass_from_previous_histograms():
    for part in read(CURRENT / "run_plan.json")["partitions"]:
        audit = read(AUDIT / f"split-{part['split_seed']}.json")
        classes, table = audit["by_class"], part["fit_contributions"]
        assert set(classes) == set(table)
        n = part["fit_rows"]
        raw = {c: min(10., sqrt(n / (9 * v["rows"]))) for c, v in classes.items()}
        mean = sum(raw[c] * v["rows"] for c, v in classes.items()) / n
        for c, summary in table.items():
            cells = summary["per_robot"]
            expected = {k: r["by_class"][c] for k, r in audit["by_robot"].items() if c in r["by_class"]}
            assert cells.keys() == expected.keys()
            runs = []
            for robot, cell in sorted(cells.items()):
                hist = expected[robot]["length_counts"]
                assert cell["length_counts"] == hist
                lengths = [int(k) for k, v in hist.items() for _ in range(v)]
                # Repeat once per window, not once per run.
                u = [(1 + 1 / sqrt(l)) / 2 for l in lengths]
                divisor = sum(l * a for l, a in zip(lengths, u)) / sum(lengths)
                items = [(l, a / divisor) for l, a in zip(lengths, u)]
                runs.extend(items)
                check_mass(cell, items, raw[c] / mean)
            check_mass(summary, runs, raw[c] / mean)
            assert summary["rows"] == classes[c]["rows"]


def check_mass(row, runs, base):
    assert row["rows"] == sum(l for l, _ in runs) and row["runs"] == len(runs)
    assert 0.5 <= row["min_multiplier"] <= row["max_multiplier"] <= 2
    assert row["min_multiplier"] == pytest.approx(min(m for _, m in runs))
    assert row["max_multiplier"] == pytest.approx(max(m for _, m in runs))
    assert row["weight_before"] == pytest.approx(base * row["rows"], rel=1e-11)
    assert row["weight_after"] == pytest.approx(row["weight_before"], rel=1e-11)
    top = sorted(runs, key=lambda item: -item[0])[:3]
    assert row["top3_rows"] == sum(l for l, _ in top)
    assert row["top3_share_before"] == pytest.approx(row["top3_rows"] / row["rows"])
    assert row["top3_share_after"] == pytest.approx(sum(l * m for l, m in top) / row["rows"])


def test_fresh_controls_manifests_and_event_order():
    plan, report = read(CURRENT / "run_plan.json"), read(CURRENT / "weight_report.json")
    start, *steps, end = events(CURRENT)
    assert start["event"] == "run_started" and start["plan_sha256"] == report["plan_sha256"]
    assert end["event"] == "run_completed" and len(steps) == 2
    times = [plan["created_at_utc"], start["time_utc"]]
    for part, result, event in zip(plan["partitions"], report["completed_partitions"], steps):
        path = CURRENT / result["report_file"]
        assert event["event"] == "partition_completed" and all(event[k] == v for k, v in result.items())
        assert result["report_sha256"] == sha(path) and result["split_seed"] == read(path)["split_seed"]
        old = read(PREVIOUS / result["report_file"])["experiments"][BASE]
        rows = read(path)["experiments"]
        assert result["full_metrics_reproduced"] and rows[BASE]["holdout_metrics"] == old["holdout_metrics"]
        assert result["full_model_reproduced"] and rows[BASE]["model_sha256"] == old["model_sha256"]
        assert part["reference_flat_metrics_sha256"] == spec_hash(old["holdout_metrics"])
        for mode in (BASE, ADJUSTED):
            row, folder = rows[mode], path.parent / mode
            assert row["parameters"] == plan["parameters"] and row["feature_policy"] == plan["feature_policy"]
            assert row["reloaded_scores_match"] and row["diagnostic_only"] and not row["automatic_promotion"]
            assert row["weight_policy_sha256"] == plan["weight_policy_sha256"][mode]
            assert row["sample_weight_sha256"] == part["weight_sha256"][mode]
            assert all(row[k] == part[k] for k in ("fit_index_sha256", "fit_labels_sha256"))
            assert row["manifest_sha256"] == sha(folder / "full.json")
            assert all(row[k] == v for k, v in read(folder / "full.json").items())
            begin, done = events(folder)
            assert begin["event"] == "fit_started" and done["event"] == "fit_completed"
            assert done["model_sha256"] == row["model_sha256"] and done["actual_iterations"] == 80
            assert done["macro_f1"] == result["macro_f1"][mode] == row["holdout_metrics"]["macro_f1"]
            times.extend([begin["time_utc"], done["time_utc"]])
        times.append(event["time_utc"])
    times.extend([report["completed_at_utc"], end["time_utc"]])
    timeline = [datetime.fromisoformat(t) for t in times]
    assert timeline == sorted(timeline)
    log = (CURRENT / "training.log").read_text().splitlines()
    assert [line.split("=")[1] for line in log if line.startswith("weight_policy=")] == [BASE, ADJUSTED] * 2


def test_paired_marginals_reproduce_all_matrices_and_error_counts():
    plan, pairs = read(CURRENT / "run_plan.json"), read(CURRENT / "paired_counts.json")
    names = plan["class_order"]
    n = names.index("정상")
    for part, paired in zip(plan["partitions"], pairs["partitions"]):
        seed = part["split_seed"]
        rows = read(CURRENT / f"split-{seed}/weight_partition.json")["experiments"]
        assert paired["both_metrics_reproduced"] and paired["holdout_index_sha256"] == part["holdout_index_sha256"]
        assert set(paired["by_robot"]) == set(part["holdout_assets"])
        cubes = {}
        for robot, records in paired["by_robot"].items():
            cube = np.zeros((9, 9, 9), dtype=np.int64)
            for i, j, k, count in records:
                assert all(type(x) is int and 0 <= x < 9 for x in (i, j, k))
                assert type(count) is int and count > 0 and not cube[i, j, k]
                cube[i, j, k] = count
            cubes[robot] = cube
        total = sum(cubes.values())
        assert total.sum() == part["holdout_rows"]
        for mode, axis in ((BASE, 2), (ADJUSTED, 1)):
            metrics = rows[mode]["holdout_metrics"]
            evidence, errors = _classification_evidence(metrics)
            assert evidence and not errors and metrics["class_order"] == names
            analysis = metrics["asset_error_analysis"]
            assert not analysis["used_for_selection"] and set(analysis["per_asset"]) == set(cubes)
            np.testing.assert_array_equal(total.sum(axis), metrics["confusion_matrix"])
            for robot, cube in [*cubes.items(), (None, total)]:
                cm = cube.sum(axis)
                summary = analysis["overall"] if robot is None else analysis["per_asset"][robot]
                np.testing.assert_array_equal(cm, summary["confusion_matrix"])
                assert cm.sum() == summary["rows"] and cm.trace() == summary["correct_rows"]
                normal = cm[n].sum()
                for key, count, den in (("normal_false_alarm", normal - cm[n, n], normal),
                                        ("fault_miss", cm[:, n].sum() - cm[n, n], cm.sum() - normal)):
                    assert summary[key + "_rows"] == count
                    assert summary[key + "_rate"] == (pytest.approx(count / den, abs=5.01e-7) if den else None)
                classes = metrics["per_class"] if robot is None else rows[mode]["per_robot_class_metrics"][robot]
                for i, name in enumerate(names):
                    p, t, tp = cm[:, i].sum(), cm[i].sum(), cm[i, i]
                    assert classes[name]["support"] == t
                    for key, num, den in (("precision", tp, p), ("recall", tp, t), ("f1-score", 2 * tp, p + t)):
                        undefined = 0 if robot is None else None
                        assert classes[name][key] == (pytest.approx(num / den) if den else undefined)
        # Recovered faults and new misses are directed counts, not just their difference.
        faults = np.delete(total, n, axis=0)
        recovered = faults[:, n, :].sum() - faults[:, n, n].sum()
        missed = faults[:, :, n].sum() - faults[:, n, n].sum()
        assert (recovered, missed) == {100: (377, 43), 2026: (15, 73)}[seed]
        e = names.index("E-INF-E")
        if seed == 100:
            assert total[e, n, e] == 44 and total[e, n, names.index("E-INF-A")] == 333
        else:
            assert total[e, e, n] == 9
