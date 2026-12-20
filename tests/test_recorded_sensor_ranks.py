"""Reconcile the published fit-only counts without private sensor rows."""
import hashlib
import json
import math
from pathlib import Path

import pytest

EXP = Path(__file__).resolve().parents[1] / "docs/experiments"
CURRENT = EXP / "diagnosis-sensor-ranks-20261220"
PARENT = EXP / "diagnosis-run-weights-20261218"
RUNS = EXP / "diagnosis-fit-runs-20261217"
CHANNELS = ["batteryLevel", "speed", "degree", "collision", "obstacle"]
COLUMNS = [f"{s}.{k}" for s in ("mean", "std", "last10_minus_first10") for k in CHANNELS]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_recorded_chain_and_scope():
    plan = read(CURRENT / "run_plan.json")
    report = read(CURRENT / "sensor_ranks_report.json")
    old = read(PARENT / "run_plan.json")
    for item in (plan, report):
        assert item["diagnostic_only"]
        assert not any(item[k] for k in ("model_trained", "model_evaluated", "official_validation_read",
                                          "holdout_statistics_used", "feature_selection", "automatic_promotion"))
    assert report["input_hashes_unchanged"] and report["resources"]["process_peak_rss_bytes"] > 0
    assert plan["channels"] == [0, 1, 4, 5, 6] and plan["class_order"] == old["class_order"]
    assert plan["columns"] == {str(150 + i): k for i, k in enumerate(COLUMNS)}
    assert (plan["fault"], plan["normal"]) == ("E-INF-E", "정상")
    hashes = plan["lineage_sha256"]
    assert hashes["weight_report"] == sha(PARENT / "weight_report.json")
    assert hashes["weight_plan"] == sha(PARENT / "run_plan.json")
    assert hashes["audit_report"] == sha(RUNS / "fit_runs_report.json")
    assert hashes["audit_plan"] == sha(RUNS / "run_plan.json")
    for k, v in old["lineage_sha256"].items():
        if k.endswith(".py") or k in ("training_windows", "dataset_metadata", "serving_dataset_metadata",
                                      "serving_model_metadata"):
            assert hashes[k] == v
    start, *events, end = [json.loads(s) for s in (CURRENT / "training_events.jsonl").read_bytes().splitlines()]
    assert start["event"] == "audit_started" and end["event"] == "audit_completed"
    assert sha(CURRENT / "run_plan.json") == start["plan_sha256"] == report["plan_sha256"]
    assert end["report_sha256"] == sha(CURRENT / "sensor_ranks_report.json")
    stdout = (CURRENT / "audit.log").read_text().splitlines()
    assert len(stdout) == len(events) == len(plan["partitions"]) == len(report["completed_partitions"]) == 2
    for i, seed in enumerate((100, 2026)):
        item = report["completed_partitions"][i]
        assert events[i]["event"] == "partition_completed" and all(events[i][k] == v for k, v in item.items())
        assert seed == item["split_seed"] and item["report_file"] == f"split-{seed}.json"
        assert item["report_sha256"] == sha(CURRENT / item["report_file"])
        assert item["robots"] == 2 and item["checked_columns"] == 30
        assert stdout[i] == f"split={seed} robots=2 fault={item['fault_rows']} normal={item['normal_rows']}"


@pytest.mark.parametrize("index,seed,fault,normal", [(0, 100, 330, 80611), (1, 2026, 13943, 54534)])
def test_all_fit_robots_run_concentration_and_pair_totals(index, seed, fault, normal):
    plan = read(CURRENT / "run_plan.json")
    part = plan["partitions"][index]
    previous = read(PARENT / "run_plan.json")["partitions"][index]
    runs = read(RUNS / f"split-{seed}.json")
    result = read(CURRENT / f"split-{seed}.json")
    assert result["plan_sha256"] == sha(CURRENT / "run_plan.json")
    assert seed == result["split_seed"] == runs["split_seed"] == part["split_seed"]
    assert plan["lineage_sha256"][f"audit_split_{seed}"] == sha(RUNS / f"split-{seed}.json")
    for key in ("fit_rows", "fit_assets", "fit_index_sha256", "fit_labels_sha256",
                "fit_assets_sha256", "fit_robot_codes_sha256", "fit_counts_sha256"):
        assert part[key] == previous[key]
    robots = result["by_robot"]
    assert set(robots) == set(part["robots"]) == set(previous["fit_contributions"]["E-INF-E"]["per_robot"])
    assert set(robots) <= set(part["fit_assets"]) and not set(robots) & set(previous["holdout_assets"])
    item = read(CURRENT / "sensor_ranks_report.json")["completed_partitions"][index]
    assert sum(x["fault_rows"] for x in robots.values()) == item["fault_rows"] == fault
    assert sum(x["normal_rows"] for x in robots.values()) == item["normal_rows"] == normal
    for robot, comparison in robots.items():
        assert not comparison["missing_groups"]
        assert list(comparison["columns"]) == COLUMNS
        for label, group in (("E-INF-E", "fault"), ("정상", "normal")):
            cell = part["robots"][robot]["runs"][label]
            original = runs["by_robot"][robot]["by_class"][label]
            lengths = [int(k) for k, count in original["length_counts"].items() for _ in range(count)]
            assert cell["rows"] == sum(lengths) == comparison[group + "_rows"]
            assert cell["runs"] == len(lengths) and cell["top3_rows"] == sum(sorted(lengths)[-3:])
            assert cell["top3_share"] == cell["top3_rows"] / cell["rows"]
        for row in comparison["columns"].values():
            g, t, l = (row[k] for k in ("greater", "equal", "less"))
            assert all(type(n) is int and n >= 0 for n in (g, t, l))
            assert g + t + l == row["pairs"] == comparison["fault_rows"] * comparison["normal_rows"]
            assert row["signed_effect"] == (g - l) / row["pairs"]
            for group in ("fault", "normal"):
                dist = row[group]
                q1, median, q3 = dist["q1"], dist["median"], dist["q3"]
                assert all(math.isfinite(x) for x in (q1, median, q3)) and q1 <= median <= q3
                if dist["constant"]:
                    assert q1 == median == q3
            if t == row["pairs"]:
                assert row["fault"]["constant"] and row["fault"] == row["normal"]


def test_recorded_direction_and_ties_are_not_turned_into_performance():
    for seed in (100, 2026):
        rows = read(CURRENT / f"split-{seed}.json")["by_robot"]
        for robot, row in rows.items():
            metrics = row["columns"]
            assert metrics["mean.batteryLevel"]["signed_effect"] > 0
            assert metrics["mean.degree"]["signed_effect"] < 0
            for key in ("mean.speed", "std.speed"):
                effect = metrics[key]["signed_effect"]
                assert effect < 0 if seed == 100 else effect > 0
            if robot != "배송로봇04":
                for key in COLUMNS:
                    if key.endswith((".collision", ".obstacle")):
                        assert metrics[key]["pairs"] == metrics[key]["equal"]
            if seed == 100:
                battery = metrics["mean.batteryLevel"]["fault"]
                assert battery["constant"] and battery["median"] == 100
