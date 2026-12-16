"""Reconstruct the published fit-weight and holdout evidence without private data or model files."""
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
from diagnosis_robot_weights import ADJUSTED, BASE, policy_specs

CURRENT = ROOT / "docs/experiments/diagnosis-robot-weights-20261216"
PREVIOUS = ROOT / "docs/experiments/diagnosis-centered-20261215"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def events(folder):
    return [json.loads(line) for line in (folder / "training_events.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="module")
def report():
    return read(CURRENT / "weight_report.json")


def test_fixed_scope_and_full_reference(report):
    plan, old = report["plan"], read(PREVIOUS / "run_plan.json")
    assert plan == read(CURRENT / "run_plan.json")
    assert report["input_hashes_unchanged"] and report["completed_fits"] == plan["planned_fits"] == 4
    assert report["diagnostic_only"] and plan["diagnostic_only"]
    for source in (report, plan):
        assert not any(source[k] for k in ("automatic_selection", "automatic_promotion",
                                            "operating_model_evaluated", "official_validation_evaluated"))
    assert report["resources"]["process_lifetime_peak_rss_bytes"] > 0 and report["resources"]["loop_seconds"] > 0
    assert plan["data_kind"] == "aihub_recorded" and plan["normal_ratio"] is None
    assert plan["training_seed"] == 42 and plan["rounds"] == 80
    assert plan["parameters"] == old["parameters"] and plan["context_encoding"] == "numeric"
    assert plan["reused_training_holdouts"]
    assert not any(plan[k] for k in ("fit_eval_set", "early_stopping", "window_or_label_changed", "policy_or_seed_search"))
    assert plan["feature_policy"] == old["feature_policies"]["full"]
    assert plan["feature_policy_sha256"] == spec_hash(plan["feature_policy"])
    assert plan["weight_policies"] == policy_specs()
    assert plan["weight_policy_sha256"] == {k: spec_hash(v) for k, v in policy_specs().items()}
    hashes = plan["lineage_sha256"]
    assert hashes["reference_report"] == digest(PREVIOUS / "centered_report.json")
    assert hashes["reference_plan"] == digest(PREVIOUS / "run_plan.json")
    for key in ("training_windows", "dataset_metadata", "serving_dataset_metadata", "serving_model_metadata"):
        assert hashes[key] == old["lineage_sha256"][key]
    assert [r["split_seed"] for r in plan["partitions"]] == [100, 2026]
    assert [r["split_seed"] for r in report["completed_partitions"]] == [100, 2026]
    for part, prior in zip(plan["partitions"], old["partitions"]):
        assert {k: part[k] for k in prior} == prior
        assert part["fit_rows"] + part["holdout_rows"] == 807665
        assert len(part["fit_assets"]) == 18 and len(part["holdout_assets"]) == 5
        assert not set(part["fit_assets"]) & set(part["holdout_assets"])
        assert not part["holdout_support"]["sufficient_support"]
        assert part["changed"] and part["weight_sha256"][ADJUSTED] != part["sample_weight_sha256"]
        assert part["weight_sha256"][BASE] == part["sample_weight_sha256"]


def test_reconstruct_each_fit_contribution_from_robot_counts(report):
    for part in report["plan"]["partitions"]:
        table = part["fit_contributions"]
        total = part["fit_rows"]
        assert set(table) == set(part["holdout_support"]["class_order"])
        assert sum(row["rows"] for row in table.values()) == total
        # Independently reproduce sqrt_balanced's cap and its row-weighted normalization.
        raw = {c: min(10.0, sqrt(total / (9 * row["rows"]))) for c, row in table.items()}
        divisor = sum(raw[c] * row["rows"] for c, row in table.items()) / total
        for c, row in table.items():
            n, g, cells = row["rows"], row["robots"], row["per_robot"]
            assert set(cells) <= set(part["fit_assets"]) and len(cells) == g
            assert sum(cell["rows"] for cell in cells.values()) == n
            assert row["weight_before"] == pytest.approx(n * raw[c] / divisor, rel=1e-12)
            assert row["weight_after"] == pytest.approx(row["weight_before"], rel=1e-12)
            clipped = {r: max(0.5, min(2, sqrt(n / (g * cell["rows"])))) for r, cell in cells.items()}
            mean = sum(clipped[r] * cell["rows"] for r, cell in cells.items()) / n
            for robot, cell in cells.items():
                assert cell["rows"] > 0 and cell["clipped_factor"] == pytest.approx(clipped[robot])
                assert cell["multiplier"] == pytest.approx(clipped[robot] / mean)
                share = cell["rows"] / n
                assert cell["share_before"] == pytest.approx(share)
                assert cell["share_after"] == pytest.approx(share * clipped[robot] / mean)
                for point in ("before", "after"):
                    assert cell["weight_" + point] == pytest.approx(cell["share_" + point] * row["weight_" + point])
            for point in ("before", "after"):
                assert row["max_share_" + point] == pytest.approx(max(x["share_" + point] for x in cells.values()))
        assert table["E-INF-A"]["robots"] == 1
        assert table["E-INF-A"]["max_share_before"] == table["E-INF-A"]["max_share_after"] == 1


def test_controls_models_and_events_match_the_predeclared_run(report):
    plan = report["plan"]
    hashes = plan["lineage_sha256"]
    records = events(CURRENT)
    assert [r["event"] for r in records] == ["run_started", "partition_completed", "partition_completed", "run_completed"]
    assert records[0]["plan_sha256"] == digest(CURRENT / "run_plan.json")
    assert records[0]["planned_fits"] == records[-1]["completed_fits"] == 4
    timeline = [plan["created_at_utc"], records[0]["time_utc"]]
    for part, item, event in zip(plan["partitions"], report["completed_partitions"], records[1:3]):
        seed = part["split_seed"]
        assert item["split_seed"] == seed and {k: event[k] for k in item} == item
        path = CURRENT / item["report_file"]
        assert path == CURRENT / f"split-{seed}/weight_partition.json" and digest(path) == item["report_sha256"]
        previous = PREVIOUS / path.parent.name
        assert digest(previous / "centered_partition.json") == hashes[f"reference_split_{seed}"]
        assert digest(previous / "full.json") == hashes[f"reference_manifest_{seed}"]
        old = read(previous / "centered_partition.json")["experiments"][0]
        child = read(path)
        assert child["split"] == part and list(child["experiments"]) == [BASE, ADJUSTED]
        control = child["experiments"][BASE]
        assert item["full_metrics_reproduced"] == (control["holdout_metrics"] == old["holdout_metrics"])
        assert item["full_model_reproduced"] == (control["model_sha256"] == old["model_sha256"])
        assert part["reference_model_sha256"] == old["model_sha256"]
        assert part["reference_flat_metrics_sha256"] == spec_hash(old["holdout_metrics"])
        for mode, row in child["experiments"].items():
            folder = path.parent / mode
            assert row["feature_policy"] == plan["feature_policy"] and row["parameters"] == plan["parameters"]
            assert row["class_order"] == old["class_order"] == row["holdout_metrics"]["class_order"]
            assert row["weight_policy_sha256"] == plan["weight_policy_sha256"][mode]
            assert row["sample_weight_sha256"] == part["weight_sha256"][mode]
            assert all(row[k] == part[k] for k in ("fit_labels_sha256", "fit_index_sha256"))
            assert row["diagnostic_only"] and not row["automatic_promotion"] and row["reloaded_scores_match"]
            assert row["model_file"] == "full.lgb.txt" and len(bytes.fromhex(row["model_sha256"])) == 32
            assert digest(folder / "full.json") == row["manifest_sha256"]
            assert all(row[k] == v for k, v in read(folder / "full.json").items())
            start, end = events(folder)
            assert start["event"] == "fit_started" and end["event"] == "fit_completed"
            assert start["feature_policy_sha256"] == row["feature_policy_sha256"] == plan["feature_policy_sha256"]
            assert end["actual_iterations"] == row["actual_iterations"] == 80
            assert end["model_sha256"] == row["model_sha256"]
            assert end["macro_f1"] == row["holdout_metrics"]["macro_f1"] == item["macro_f1"][mode]
            timeline.extend([start["time_utc"], end["time_utc"]])
        timeline.append(event["time_utc"])
    timeline.extend([report["completed_at_utc"], records[-1]["time_utc"]])
    times = [datetime.fromisoformat(t) for t in timeline]
    assert times == sorted(times)
    log = (CURRENT / "training.log").read_text(encoding="utf-8").splitlines()
    assert [line.split("=")[1] for line in log if line.startswith("weight_policy=")] == [BASE, ADJUSTED] * 2


def test_per_class_and_per_robot_evidence_from_integer_counts(report):
    for item in report["completed_partitions"]:
        child = read(CURRENT / item["report_file"])
        for row in child["experiments"].values():
            metrics = row["holdout_metrics"]
            valid, errors = _classification_evidence(metrics)
            assert valid and not errors
            names, analysis = metrics["class_order"], metrics["asset_error_analysis"]
            normal = names.index("정상")
            assert set(analysis["per_asset"]) == set(child["split"]["holdout_assets"]) == set(row["per_robot_class_metrics"])
            assert not analysis["used_for_selection"] and analysis["overall"]["confusion_matrix"] == metrics["confusion_matrix"]
            np.testing.assert_array_equal(sum(np.array(x["confusion_matrix"]) for x in analysis["per_asset"].values()),
                                          metrics["confusion_matrix"])
            for robot, summary in [*analysis["per_asset"].items(), (None, analysis["overall"])]:
                cm = np.asarray(summary["confusion_matrix"])
                assert cm.shape == (9, 9) and cm.dtype.kind in "iu" and (cm >= 0).all()
                assert cm.sum() == summary["rows"]
                n = cm[normal].sum()
                for key, count, den in (("normal_false_alarm", n - cm[normal, normal], n),
                                        ("fault_miss", cm[:, normal].sum() - cm[normal, normal], cm.sum() - n)):
                    assert count == summary[key + "_rows"]
                    assert summary[key + "_rate"] == (pytest.approx(count / den, abs=5.01e-7) if den else None)
                classes = metrics["per_class"] if robot is None else row["per_robot_class_metrics"][robot]
                for i, name in enumerate(names):
                    p, t, tp = cm[:, i].sum(), cm[i].sum(), cm[i, i]
                    assert classes[name]["support"] == t
                    for key, num, den in (("precision", tp, p), ("recall", tp, t), ("f1-score", 2 * tp, p + t)):
                        undefined = 0 if robot is None else None
                        assert classes[name][key] == (pytest.approx(num / den) if den else undefined)
