"""Independent reconciliation of the public tree comparison, without NPZ or native models."""
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import confusion_matrix, f1_score

EXP = Path(__file__).resolve().parents[1] / "docs/experiments"
CURRENT = EXP / "diagnosis-extra-trees-20261221"
SOURCE = EXP / "diagnosis-run-weights-20261218"
MODES = ("control", "extra_trees")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def events(folder):
    return [json.loads(line) for line in (folder / "training_events.jsonl").read_bytes().splitlines()]


def test_frozen_contract_and_report_chain():
    plan = read(CURRENT / "run_plan.json")
    previous = read(SOURCE / "run_plan.json")
    report = read(CURRENT / "tree_report.json")
    pairs = read(CURRENT / "paired_counts.json")
    for obj in (plan, report, pairs):
        assert obj["diagnostic_only"] and not any(obj[k] for k in (
            "automatic_selection", "automatic_promotion", "official_validation_evaluated", "operating_model_evaluated"))
    assert report["input_hashes_unchanged"] and report["completed_fits"] == plan["planned_fits"] == 4
    assert report["plan_sha256"] == sha(CURRENT / "run_plan.json")
    assert pairs["report_sha256"] == sha(CURRENT / "tree_report.json")
    assert pairs["columns"] == ["actual", *MODES, "windows"]
    assert pairs["class_order"] == plan["class_order"] == previous["class_order"]
    assert plan["parameters"]["control"] == previous["parameters"]
    assert plan["parameters"]["extra_trees"] == {**previous["parameters"], "extra_trees": True}
    assert plan["feature_policy"] == previous["feature_policy"] and plan["context_encoding"] == "numeric"
    assert plan["normal_ratio"] is None and plan["weight_mode"] == "sqrt_balanced"
    assert plan["weight_source"] == "fit_labels_only" and plan["data_kind"] == "aihub_recorded"
    assert plan["training_seed"] == 42 and plan["rounds"] == 80 and plan["reused_training_holdouts"]
    assert not any(plan[k] for k in ("parameter_search", "early_stopping", "fit_eval_set"))
    hashes = plan["lineage_sha256"]
    for name in ("weight_report", "run_plan", "paired_counts"):
        key = {"run_plan": "weight_plan", "paired_counts": "reference_pairs"}.get(name, name)
        assert hashes[key] == sha(SOURCE / f"{name}.json")
    for k, v in previous["lineage_sha256"].items():
        if k.endswith(".py") or k in ("training_windows", "dataset_metadata", "serving_dataset_metadata",
                                      "serving_model_metadata"):
            assert hashes[k] == v
    for rows in (plan["partitions"], report["completed_partitions"], pairs["partitions"]):
        assert [r["split_seed"] for r in rows] == [100, 2026]
    for part, old in zip(plan["partitions"], previous["partitions"]):
        assert all(part[k] == old[k] for k in old if k not in ("changed", "weight_sha256", "fit_contributions"))
        assert part["sample_weight_sha256"] == old["weight_sha256"]["sqrt_balanced"]
        assert part["fit_rows"] + part["holdout_rows"] == 807665
        assert not set(part["fit_assets"]) & set(part["holdout_assets"])
        assert not part["holdout_support"]["sufficient_support"]


def test_control_reproduction_native_settings_manifests_and_logs():
    plan, report = read(CURRENT / "run_plan.json"), read(CURRENT / "tree_report.json")
    start, *steps, end = events(CURRENT)
    assert start["plan_sha256"] == report["plan_sha256"] and len(steps) == 2
    assert end["report_sha256"] == sha(CURRENT / "tree_report.json")
    timeline = [plan["created_at_utc"], start["time_utc"]]
    for part, item, step in zip(plan["partitions"], report["completed_partitions"], steps, strict=True):
        seed = part["split_seed"]
        path = CURRENT / f"split-{seed}/tree_partition.json"
        assert item["report_file"] == path.relative_to(CURRENT).as_posix()
        assert step["event"] == "partition_completed" and all(step[k] == v for k, v in item.items())
        assert sha(path) == item["report_sha256"] and item["native_only_toggle"]
        rows = read(path)["experiments"]
        assert set(rows) == set(MODES)
        prior_path = SOURCE / f"split-{seed}/weight_partition.json"
        assert plan["lineage_sha256"][f"reference_partition_{seed}"] == sha(prior_path)
        prior = read(prior_path)["experiments"]["sqrt_balanced"]
        assert item["control_model_reproduced"] and rows["control"]["model_sha256"] == prior["model_sha256"]
        assert item["control_metrics_reproduced"] and rows["control"]["holdout_metrics"] == prior["holdout_metrics"]
        settings = rows["control"]["native_parameters"]
        assert settings["extra_trees"] is False
        assert rows["extra_trees"]["native_parameters"] == {**settings, "extra_trees": True}
        assert settings["seed"] == 42 and settings["num_threads"] == 2 and settings["num_iterations"] == 80
        for mode in MODES:
            row, folder = rows[mode], path.parent / mode
            assert sha(folder / "full.json") == row["manifest_sha256"]
            assert all(row[k] == v for k, v in read(folder / "full.json").items())
            assert row["parameters"] == plan["parameters"][mode] and row["reloaded_scores_match"]
            assert row["feature_policy"] == plan["feature_policy"] and row["class_order"] == plan["class_order"]
            assert all(row[k] == part[k] for k in ("fit_labels_sha256", "fit_index_sha256", "sample_weight_sha256"))
            begin, done = events(folder)
            assert begin["event"] == "fit_started" and done["event"] == "fit_completed"
            assert done["model_sha256"] == row["model_sha256"] and row["actual_iterations"] == 80
            assert done["macro_f1"] == item["macro_f1"][mode] == row["holdout_metrics"]["macro_f1"]
            timeline.extend([begin["time_utc"], done["time_utc"]])
        timeline.append(step["time_utc"])
    timeline.extend([report["completed_at_utc"], end["time_utc"]])
    times = [datetime.fromisoformat(v) for v in timeline]
    assert times == sorted(times)
    log = (CURRENT / "training.log").read_text().splitlines()
    assert [s.split("=")[1] for s in log if s.startswith("configuration=")] == list(MODES) * 2


def check_classes(cm, classes, names, undefined):
    for i, name in enumerate(names):
        tp, t, p = cm[i, i], cm[i].sum(), cm[:, i].sum()
        assert classes[name]["support"] == t
        for key, num, den in (("precision", tp, p), ("recall", tp, t), ("f1-score", 2 * tp, p + t)):
            assert classes[name][key] == (pytest.approx(num / den) if den else undefined)


def scores(y, pred, weights, normal):
    labels = np.arange(9)
    cm = confusion_matrix(y, pred, sample_weight=weights, labels=labels)
    healthy = y == normal
    fp = weights[healthy & (pred != normal)].sum()
    fn = weights[~healthy & (pred == normal)].sum()
    f1 = f1_score(y, pred, sample_weight=weights, labels=labels, average=None, zero_division=0)
    return cm, f1, {"accuracy": cm.trace() / cm.sum(), "macro_f1": f1.mean(),
                    "normal_false_alarm_rows": fp, "fault_miss_rows": fn,
                    "normal_false_alarm_rate": fp / weights[healthy].sum() if healthy.any() else None,
                    "fault_miss_rate": fn / weights[~healthy].sum() if (~healthy).any() else None,
                    "wrong_fault_type_rows": weights[~healthy & (pred != normal) & (pred != y)].sum(),
                    "correct_fault_type_rows": weights[~healthy & (pred == y)].sum()}


def transitions(y, b, c, w, n):
    return {"changed": w[b != c].sum(), "false_alarm_new": w[(y == n) & (b == n) & (c != n)].sum(),
            "false_alarm_resolved": w[(y == n) & (b != n) & (c == n)].sum(),
            "miss_new": w[(y != n) & (b != n) & (c == n)].sum(),
            "miss_resolved": w[(y != n) & (b == n) & (c != n)].sum(),
            "miss_resolved_to_correct_type": w[(y != n) & (b == n) & (c == y)].sum(),
            "fault_type_gained": w[(y != n) & (b != y) & (c == y)].sum(),
            "fault_type_lost": w[(y != n) & (b == y) & (c != y)].sum()}


@pytest.mark.parametrize("index", [0, 1])
def test_public_predictions_reproduce_robot_and_class_metrics(index):
    plan = read(CURRENT / "run_plan.json")
    part = plan["partitions"][index]
    pair = read(CURRENT / "paired_counts.json")["partitions"][index]
    names, seed = plan["class_order"], part["split_seed"]
    n = names.index("정상")
    rows = read(CURRENT / f"split-{seed}/tree_partition.json")["experiments"]
    assert pair["both_metrics_reproduced"] and pair["holdout_index_sha256"] == part["holdout_index_sha256"]
    assert set(pair["by_robot"]) == set(part["holdout_assets"])
    for robot, entries in pair["by_robot"].items():
        assert len(entries) == len(set(tuple(row[:3]) for row in entries))
        y, b, c, w = np.array(entries).T
        assert w.dtype.kind in "iu" and (w > 0).all()
        assert all(np.all((v >= 0) & (v < 9)) for v in (y, b, c))
        assert pair["sensitivity"]["transitions_by_robot"][robot] == transitions(y, b, c, w, n)
        for mode, pred in zip(MODES, (b, c)):
            row = rows[mode]
            analysis = row["holdout_metrics"]["asset_error_analysis"]
            assert not analysis["used_for_selection"] and set(analysis["per_asset"]) == set(part["holdout_assets"])
            summary = analysis["per_asset"][robot]
            cm, _, metrics = scores(y, pred, w, n)
            np.testing.assert_array_equal(cm, summary["confusion_matrix"])
            assert summary["rows"] == w.sum()
            for k in ("normal_false_alarm_rows", "fault_miss_rows"):
                assert summary[k] == metrics[k]
            for k in ("accuracy", "normal_false_alarm_rate", "fault_miss_rate"):
                assert summary[k] == (pytest.approx(metrics[k], abs=5.01e-7) if metrics[k] is not None else None)
            check_classes(cm, row["per_robot_class_metrics"][robot], names, None)


@pytest.mark.parametrize("index", [0, 1])
def test_full_and_omitted_robots_from_weighted_sparse_pairs(index):
    plan = read(CURRENT / "run_plan.json")
    part, names = plan["partitions"][index], plan["class_order"]
    n, seed = names.index("정상"), part["split_seed"]
    pair = read(CURRENT / "paired_counts.json")["partitions"][index]
    pairs, summary = pair["by_robot"], pair["sensitivity"]
    rows = read(CURRENT / f"split-{seed}/tree_partition.json")["experiments"]
    assert set(summary["exclude_one"]) == set(pairs)
    for omit, subset in [(None, summary["full"]), *summary["exclude_one"].items()]:
        keep = sorted(set(pairs) - {omit})
        y, b, c, w = np.array([row for r in keep for row in pairs[r]]).T
        assert subset["robots"] == keep and subset["rows"] == w.sum()
        assert subset["transitions"] == transitions(y, b, c, w, n)
        assert subset["absent_classes"] == [k for i, k in enumerate(names) if i not in y]
        for mode, pred in zip(MODES, (b, c)):
            cm, f1, result = scores(y, pred, w, n)
            assert subset[mode] == pytest.approx(result, abs=1e-14)
            for i, name in enumerate(names):
                per_class = subset["per_class"][name]
                assert per_class["support"] == cm[i].sum()
                assert per_class["robots"] == sum(any(r[0] == i for r in pairs[a]) for a in keep)
                key = "control_f1" if mode == "control" else "candidate_f1"
                assert per_class[key] == pytest.approx(f1[i], abs=1e-14)
            if omit is None:
                metrics = rows[mode]["holdout_metrics"]
                assert metrics["rows"] == part["holdout_rows"] == w.sum()
                np.testing.assert_array_equal(cm, metrics["confusion_matrix"])
                np.testing.assert_array_equal(cm, metrics["asset_error_analysis"]["overall"]["confusion_matrix"])
                check_classes(cm, metrics["per_class"], names, 0)
                for k in ("accuracy", "macro_f1", "normal_false_alarm_rate", "fault_miss_rate"):
                    assert metrics[k] == pytest.approx(result[k], abs=5.01e-7)
        for k, delta in subset["delta"].items():
            expected = subset["extra_trees"][k] - subset["control"][k]
            assert delta == pytest.approx(expected, abs=1e-14)
            if omit is not None:
                assert subset["sign_reversed"][k] == (expected * summary["full"]["delta"][k] < 0)
