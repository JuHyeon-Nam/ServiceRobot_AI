"""Check published aggregates against the frozen window counts, without NPZ or models."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

EXP = Path(__file__).resolve().parents[1] / "docs/experiments"
CURRENT = EXP / "diagnosis-holdout-runs-20261224"
SOURCE = EXP / "diagnosis-equal-runs-20261223"
MODES = ("control", "equal_runs")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_published_chain_and_frozen_models():
    plan = read(CURRENT / "run_plan.json")
    report = read(CURRENT / "holdout_runs_report.json")
    events = [json.loads(row) for row in (CURRENT / "training_events.jsonl").read_bytes().splitlines()]
    assert [v["event"] for v in events] == ["audit_started", "partition_completed", "partition_completed", "audit_completed"]
    assert events[0]["plan_sha256"] == report["plan_sha256"] == sha(CURRENT / "run_plan.json")
    assert events[-1]["report_sha256"] == sha(CURRENT / "holdout_runs_report.json")
    for obj in (plan, report):
        assert obj["diagnostic_only"] and not any(obj[k] for k in (
            "model_trained", "official_validation_read", "operating_model_evaluated", "threshold_changed", "automatic_promotion"))
    assert report["input_hashes_unchanged"] and plan["rule"]["max_gap_ns"] == 60_000_000_000
    assert plan["rule"]["transition_axes"] == list(MODES)
    old = read(SOURCE / "run_plan.json")
    digests = plan["lineage_sha256"]
    for key in ("class_order", "feature_policy"):
        assert plan[key] == old[key]
    for name in ("weight_report.json", "run_plan.json", "paired_counts.json"):
        assert digests["local/" + name] == digests[name] == sha(SOURCE / name)
    for key, digest in old["lineage_sha256"].items():
        if key.endswith(".py") or key.endswith("_metadata") or key == "training_windows":
            assert digests[key] == digest
    assert digests["audit_equal_run_pairs.py"] == read(SOURCE / "paired_counts.json")["script_sha256"]
    assert [p["split_seed"] for p in plan["partitions"]] == [100, 2026]
    for p, prior, item, event in zip(plan["partitions"], old["partitions"], report["completed_partitions"],
                                      events[1:-1], strict=True):
        assert all(v == prior[k] for k, v in p.items())
        assert item["paired_counts_reproduced"] and all(event[k] == v for k, v in item.items())
        assert item["split_seed"] == p["split_seed"] and item["windows"] == p["holdout_rows"]
        path = CURRENT / item["report_file"]
        assert sha(path) == item["report_sha256"] and read(path)["plan_sha256"] == report["plan_sha256"]
        prefix = f"split-{p['split_seed']}/"
        for k in ("fault", "normal"):
            assert read(path)["overall"][k]["runs"] == item[k + "_runs"]
        for rel in ("weight_partition.json", "control/full.json", "equal_runs/full.json"):
            assert digests[prefix + rel] == digests["local/" + prefix + rel] == sha(SOURCE / prefix / rel)
        for mode in MODES:
            sub = prefix + mode + "/"
            assert digests[sub + "full.lgb.txt"] == read(SOURCE / sub / "full.json")["model_sha256"]


def validate(block, normal):
    windows, runs = block["windows"], block["runs"]
    assert windows >= runs >= 0 and bool(windows) == bool(runs)
    matrix = np.array(block["transitions"])
    size = 2 if normal else 3
    assert matrix.dtype.kind in "iu" and matrix.shape == (size, size)
    assert matrix.sum() == runs and (matrix >= 0).all()
    for axis, name in enumerate(MODES):
        v = block[name]
        margin = matrix.sum(1 - axis).tolist()
        if normal:
            assert margin == [runs - v["alarmed_runs"], v["alarmed_runs"]]
            assert margin[1] <= v["false_alarm_windows"] <= windows - margin[0]
            assert v["alarmed_run_rate"] == (margin[1] / runs if runs else None)
        else:
            assert margin == [v["all_missed_runs"], v["wrong_only_runs"], v["typed_runs"]]
            assert v["all_missed_rate"] == (margin[0] / runs if runs else None)
            assert v["typed_run_rate"] == (margin[2] / runs if runs else None)
            misses = v["miss_windows"]
            assert misses + v["correct_type_windows"] + v["wrong_type_windows"] == windows
            assert v["correct_type_windows"] >= margin[2] and v["wrong_type_windows"] >= margin[1]
            assert margin[0] <= v["miss_windows_in_all_missed_runs"] <= misses
            assert margin[0] <= v["runs_with_misses"] <= min(misses, runs)
            assert min(3, misses) <= v["top3_miss_windows"] <= misses
            assert v["top3_miss_share"] == (v["top3_miss_windows"] / misses if misses else None)


def reconcile(total, parts, normal):
    validate(total, normal)
    for v in parts:
        validate(v, normal)
    for k in ("windows", "runs"):
        assert sum(v[k] for v in parts) == total[k]
    np.testing.assert_array_equal(sum(np.array(v["transitions"]) for v in parts), total["transitions"])
    for mode in MODES:
        for key, value in total[mode].items():
            if type(value) is int and key != "top3_miss_windows":
                assert sum(v[mode][key] for v in parts) == value
        if not normal:
            tops = [v[mode]["top3_miss_windows"] for v in parts]
            assert max(tops) <= total[mode]["top3_miss_windows"] <= sum(tops)


@pytest.mark.parametrize("seed", [100, 2026])
def test_robot_class_and_length_totals(seed):
    out = read(CURRENT / f"split-{seed}.json")
    assert out["split_seed"] == seed
    bands = {"1": (1, 1), "2-10": (2, 10), "11-30": (11, 30), "31-100": (31, 100), "101+": (101, None)}
    assert set(out["by_length"]) == set(bands)
    for key in ("fault", "normal"):
        normal = key == "normal"
        block = out["overall"][key]
        reconcile(block, [z[key] for z in out["by_robot"].values()], normal)
        reconcile(block, [z[key] for z in out["by_length"].values()], normal)
        reconcile(block, [v for label, v in out["by_class"].items() if (label == "정상") == normal], normal)
        for band, (low, high) in bands.items():
            group = out["by_length"][band][key]
            assert group["windows"] >= low * group["runs"]
            if high:
                assert group["windows"] <= high * group["runs"]
    for label, table in out["by_class"].items():
        cells = [r["by_class"][label] for r in out["by_robot"].values() if label in r["by_class"]]
        reconcile(table, cells, label == "정상")


@pytest.mark.parametrize("index", [0, 1])
def test_prior_sparse_windows_by_robot_and_type(index):
    old = read(SOURCE / "paired_counts.json")
    pair = old["partitions"][index]
    names = old["class_order"]
    out = read(CURRENT / f"split-{pair['split_seed']}.json")
    n = names.index("정상")
    assert set(pair["by_robot"]) == set(out["by_robot"])
    for robot, entries in pair["by_robot"].items():
        y, b, c, w = np.array(entries).T
        cells = out["by_robot"][robot]["by_class"]
        assert set(cells) == {names[i] for i in y}
        for label, cell in cells.items():
            keep = y == names.index(label)
            assert cell["windows"] == w[keep].sum()
            for mode, pred in zip(MODES, (b, c)):
                if label == "정상":
                    assert cell[mode]["false_alarm_windows"] == w[keep & (pred != n)].sum()
                else:
                    assert cell[mode]["miss_windows"] == w[keep & (pred == n)].sum()
                    assert cell[mode]["correct_type_windows"] == w[keep & (pred == y)].sum()
                    assert cell[mode]["wrong_type_windows"] == w[keep & (pred != n) & (pred != y)].sum()
