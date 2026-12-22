"""Reconcile the published fit-only audit without private sensor data or model files."""
from fractions import Fraction
import hashlib
import json
from math import lcm
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "docs/experiments"
CURRENT = ROOT / "diagnosis-run-ranks-20261222"
BASE = ROOT / "diagnosis-sensor-ranks-20261220"
RUNS = ROOT / "diagnosis-fit-runs-20261217"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_provenance_and_completion():
    plan = read(CURRENT / "run_plan.json")
    report = read(CURRENT / "run_ranks_report.json")
    events = [json.loads(row) for row in (CURRENT / "training_events.jsonl").read_bytes().splitlines()]
    assert [e["event"] for e in events] == ["audit_started", "partition_completed",
                                           "partition_completed", "audit_completed"]
    assert events[0]["plan_sha256"] == report["plan_sha256"] == sha(CURRENT / "run_plan.json")
    assert events[-1]["report_sha256"] == sha(CURRENT / "run_ranks_report.json")
    assert report["input_hashes_unchanged"] and plan["max_gap_ns"] == 60_000_000_000
    for obj in (plan, report):
        assert obj["diagnostic_only"] and not any(obj[k] for k in (
            "model_trained", "model_evaluated", "official_validation_read", "holdout_statistics_used",
            "feature_selection", "automatic_promotion"))
    parent = read(BASE / "run_plan.json")
    hashes = plan["lineage_sha256"]
    assert hashes["ranks_plan"] == sha(BASE / "run_plan.json")
    assert hashes["ranks_report"] == sha(BASE / "sensor_ranks_report.json")
    assert parent["lineage_sha256"].items() <= hashes.items()
    for key in ("columns", "class_order", "ties", "fault", "normal"):
        assert plan[key] == parent[key]
    assert list(plan["columns"]) == [str(i) for i in range(150, 165)]
    assert [p["split_seed"] for p in plan["partitions"]] == [100, 2026]
    for part, old, done, event in zip(plan["partitions"], parent["partitions"],
                                      report["completed_partitions"], events[1:-1], strict=True):
        seed = part["split_seed"]
        assert all(part[k] == v for k, v in old.items())
        assert done["split_seed"] == seed and all(event[k] == v for k, v in done.items())
        name = f"split-{seed}.json"
        assert done["report_file"] == name and done["report_sha256"] == sha(CURRENT / name)
        assert hashes[f"audit_split_{seed}"] == sha(RUNS / name)
        assert hashes[f"ranks_{seed}"] == sha(BASE / name)
        assert read(CURRENT / name)["plan_sha256"] == report["plan_sha256"]
        history = read(RUNS / name)
        assert part["fit_runs"] == history["overall"]["runs"]
        assert part["fit_cells"] == sum(len(r["by_class"]) for r in history["by_robot"].values())


def check_counts(row, pairs, scale):
    g, t, small = (int(row[k]) for k in ("greater", "equal", "less"))
    assert row["pairs"] == pairs and min(g, t, small) >= 0
    assert g + t + small == pairs * scale
    effect = Fraction(g - small, pairs * scale)
    assert row["signed_effect"] == float(effect)
    assert row["tie_rate"] == float(Fraction(t, pairs * scale))
    assert row["direction"] == (effect > 0) - (effect < 0)
    return effect


@pytest.mark.parametrize("index", [0, 1])
def test_window_counts_and_exact_run_units(index):
    plan = read(CURRENT / "run_plan.json")
    part = plan["partitions"][index]
    summary = read(CURRENT / "run_ranks_report.json")["completed_partitions"][index]
    name = summary["report_file"]
    old, cells, actual = (read(folder / name)["by_robot"] for folder in (BASE, RUNS, CURRENT))
    assert set(actual) == set(old) == set(part["robots"])
    checked = reversals = tied = 0
    for robot, row in actual.items():
        scale = 1
        for label in ("fault", "normal"):
            cell = cells[robot]["by_class"][plan[label]]
            assert row[label + "_rows"] == cell["rows"] == old[robot][label + "_rows"]
            assert row[label + "_runs"] == cell["runs"]
            scale *= lcm(*map(int, cell["length_counts"]))
        assert set(row["columns"]) == set(plan["columns"].values())
        for key, col in row["columns"].items():
            counts, mass = col["window"], col["run"]
            baseline = old[robot]["columns"][key]
            assert all(counts[k] == baseline[k] for k in ("greater", "equal", "less", "pairs", "signed_effect"))
            before = check_counts(counts, row["fault_rows"] * row["normal_rows"], 1)
            assert mass["units_per_pair"] == str(scale)
            after = check_counts(mass, row["fault_runs"] * row["normal_runs"], scale)
            assert col["reversed"] == (before * after < 0)
            for k in ("greater", "equal", "less"):
                assert (counts[k] == 0) == (int(mass[k]) == 0)
            reversals += col["reversed"]
            tied += counts["equal"] == counts["pairs"]
            checked += 1
    assert checked == summary["checked_columns"] == 30
    assert reversals == summary["reversals"] and tied == summary["all_ties"]


def test_reported_changes_and_ties():
    changes, constants = set(), set()
    for seed in (100, 2026):
        for robot, row in read(CURRENT / f"split-{seed}.json")["by_robot"].items():
            for name, col in row["columns"].items():
                if col["reversed"]:
                    changes.add((robot, name))
                if col["run"]["direction"] == 0:
                    assert col["run"]["tie_rate"] == 1 and col["window"]["tie_rate"] == 1
                    constants.add((robot, name))
    assert changes == {("배송로봇02", "std.speed"), ("배송로봇02", "last10_minus_first10.degree"),
                       ("배송로봇04", "last10_minus_first10.speed"), ("배송로봇04", "last10_minus_first10.collision")}
    assert constants == {(f"배송로봇0{i}", f"{stat}.{sensor}") for i in (1, 2, 3)
                         for stat in ("mean", "std", "last10_minus_first10") for sensor in ("collision", "obstacle")}
