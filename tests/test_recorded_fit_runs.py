"""Cross-check the public audit against the published fit tables, without raw windows."""
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import struct

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
BASE = DOCS / "diagnosis-fit-runs-20261217"
PRIOR = DOCS / "diagnosis-robot-weights-20261216"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spec_hash(obj):
    encoded = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def test_fixed_plan_and_source_membership():
    plan = read(BASE / "run_plan.json")
    parent = read(PRIOR / "weight_report.json")
    hashes = plan["lineage_sha256"]
    assert hashes["reference_report"] == digest(PRIOR / "weight_report.json")
    assert hashes["reference_plan"] == digest(PRIOR / "run_plan.json")
    for name in ("training_windows", "dataset_metadata", "serving_dataset_metadata", "serving_model_metadata"):
        assert hashes[name] == parent["plan"]["lineage_sha256"][name]
    assert plan["training_rows"] == 807665 and plan["data_kind"] == "aihub_recorded"
    rule = plan["rule"]
    assert plan["rule_sha256"] == spec_hash(rule)
    assert rule["order"] == ["robot_id", "target_utc_ns"] and rule["duplicate_robot_time"] == "reject"
    assert rule["cut_on_gap_strictly_above_ns"] == 60_000_000_000
    assert rule["include_normal"] and rule["cut_on_robot_change"] and rule["cut_on_label_change"]
    assert not rule["fill_missing_targets"]
    assert [s["split_seed"] for s in plan["partitions"]] == [100, 2026]
    for current, old in zip(plan["partitions"], parent["plan"]["partitions"]):
        seed = current["split_seed"]
        assert hashes[f"reference_split_{seed}"] == digest(PRIOR / f"split-{seed}/weight_partition.json")
        for k in ("split_seed", "fit_rows", "fit_assets", "fit_index_sha256", "fit_labels_sha256"):
            assert current[k] == old[k]
        assert not set(current["fit_assets"]) & set(old["holdout_assets"])
        assert current["fit_assets_sha256"] == spec_hash(old["fit_assets"])
        assert len(bytes.fromhex(current["fit_robot_codes_sha256"])) == 32
        assert plan["class_order"] == old["holdout_support"]["class_order"]


def check_totals(summary, histogram):
    lengths = sorted(histogram.elements(), reverse=True)
    assert summary["runs"] == len(lengths)
    assert summary["singletons"] == lengths.count(1)
    assert summary["rows"] == sum(lengths)
    for key, count in (("longest", 1), ("top3", 3)):
        n = sum(lengths[:count])
        assert summary[key + "_rows"] == n
        assert summary[key + "_share"] == pytest.approx(n / sum(lengths), abs=1e-14)


@pytest.mark.parametrize("index", [0, 1])
def test_reconstruct_robot_class_and_partition_from_length_counts(index):
    plan = read(BASE / "run_plan.json")
    split = plan["partitions"][index]
    table = read(PRIOR / "run_plan.json")["partitions"][index]["fit_contributions"]
    report = read(BASE / f"split-{split['split_seed']}.json")
    robots, classes = report["by_robot"], report["by_class"]
    assert set(robots) == set(split["fit_assets"]) and set(classes) == set(table)
    by_class = {k: Counter() for k in classes}
    total = Counter()
    for robot, row in robots.items():
        cells = row["by_class"]
        assert set(cells) == {k for k, v in table.items() if robot in v["per_robot"]}
        by_robot = Counter()
        for name, cell in cells.items():
            assert cell["rows"] == table[name]["per_robot"][robot]["rows"]
            raw = cell["length_counts"]
            assert all(str(int(k)) == k and 0 < int(k) <= cell["rows"] and type(v) is int and v > 0
                       for k, v in raw.items())
            hist = Counter({int(k): v for k, v in raw.items()})
            assert sum(hist.values()) <= cell["rows"]
            check_totals(cell, hist)
            by_robot.update(hist)
            by_class[name].update(hist)
        check_totals(row, by_robot)
        total.update(by_robot)
    for name, summary in classes.items():
        assert summary["robots"] == table[name]["robots"]
        assert summary["rows"] == table[name]["rows"]
        check_totals(summary, by_class[name])
    check_totals(report["overall"], total)
    assert report["overall"]["rows"] == split["fit_rows"]
    raw_counts = b"".join(struct.pack("<q", robots[r]["by_class"].get(c, {}).get("rows", 0))
                          for c in plan["class_order"] for r in split["fit_assets"])
    assert hashlib.sha256(raw_counts).hexdigest() == split["fit_counts_sha256"]


def test_result_hashes_scope_and_audit_order():
    plan = read(BASE / "run_plan.json")
    report = read(BASE / "fit_runs_report.json")
    for obj in (report, plan):
        assert obj["diagnostic_only"]
        assert not any(obj[k] for k in ("official_validation_read", "model_trained", "model_evaluated",
                                       "sensor_payloads_loaded", "automatic_promotion"))
    assert report["input_hashes_unchanged"] and report["resources"]["elapsed_seconds"] > 0
    events = [json.loads(s) for s in (BASE / "training_events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["event"] for e in events] == ["audit_started", "partition_started", "partition_completed",
                                             "partition_started", "partition_completed", "audit_completed"]
    assert events[0]["plan_sha256"] == report["plan_sha256"] == digest(BASE / "run_plan.json")
    assert events[-1]["report_sha256"] == digest(BASE / "fit_runs_report.json")
    entries = report["completed_partitions"]
    assert [e["split_seed"] for e in entries] == [100, 2026]
    console, crosscheck = [], []
    for entry, start, end in zip(entries, events[1::2], events[2::2]):
        seed = entry["split_seed"]
        assert start["split_seed"] == seed and {k: end[k] for k in entry} == entry
        path = BASE / f"split-{seed}.json"
        assert path.name == entry["report_file"] and digest(path) == entry["report_sha256"]
        result = read(path)
        assert result["plan_sha256"] == report["plan_sha256"] and result["split_seed"] == seed
        rows, runs = result["overall"]["rows"], result["overall"]["runs"]
        assert (entry["fit_rows"], entry["runs"]) == (rows, runs)
        pairs = sum(len(x["by_class"]) for x in result["by_robot"].values())
        console.append(f"split={seed} fit_rows={rows} runs={runs}")
        crosscheck.append(f"verified {seed} fit rows {rows} robot/class histograms {pairs} runs {runs}")
    assert (BASE / "audit.log").read_text().splitlines() == console
    assert (BASE / "crosscheck.log").read_text().splitlines() == crosscheck
    stamps = [plan["created_at_utc"], *(e["time_utc"] for e in events[:-1]),
              report["completed_at_utc"], events[-1]["time_utc"]]
    times = [datetime.fromisoformat(s) for s in stamps]
    assert times == sorted(times)
