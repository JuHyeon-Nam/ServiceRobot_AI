"""Check published round counts against the preceding experiment, without models."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import pytest

EXP = Path(__file__).resolve().parents[1] / "docs/experiments"
ROOT = EXP / "diagnosis-rare-rounds-20261229"
PRIOR = EXP / "diagnosis-min-child-20261228"
MODES = ["control", "child160"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def test_public_replay_chain():
    plan = read(ROOT / "run_plan.json")
    report = read(ROOT / "rare_rounds_report.json")
    events = [json.loads(line) for line in (ROOT / "training_events.jsonl").read_bytes().splitlines()]
    assert [r["event"] for r in events] == ["audit_started", "partition_completed", "partition_completed",
                                              "audit_completed"]
    assert events[0]["plan_sha256"] == report["plan_sha256"] == sha(ROOT / "run_plan.json")
    assert events[-1]["report_sha256"] == sha(ROOT / "rare_rounds_report.json")
    for obj in (plan, report):
        assert obj["diagnostic_only"] and obj["new_fits"] == 0
        assert not any(obj[key] for key in ("automatic_selection", "automatic_promotion", "round_selection",
                                            "threshold_changed", "official_validation_evaluated",
                                            "operating_model_evaluated"))
    assert report["input_hashes_unchanged"] and plan["rounds"] == 80
    assert plan["rule"]["target"] == "E-RBT-N" and plan["modes"] == MODES
    old = read(PRIOR / "run_plan.json")
    assert all(plan[k] == old[k] for k in ("partitions", "class_order", "feature_policy", "environment"))
    hashes = plan["lineage_sha256"]
    assert all(hashes[k] == v for k, v in old["lineage_sha256"].items())
    for name, digest in hashes.items():
        if name.startswith("public/"):
            f = name.removeprefix("public/")
            assert sha(PRIOR / f) == digest == hashes["local/" + f]
    assert len(report["completed_partitions"]) == 2
    for seed, item, event in zip((100, 2026), report["completed_partitions"], events[1:3], strict=True):
        assert item["split_seed"] == seed and all(event[k] == v for k, v in item.items())
        assert item["raw_prefixes_verified"] and item["full_robot_pairs_verified"]
        path = ROOT / f"split-{seed}.json"
        assert item["report_sha256"] == sha(path) and item["report_file"] == path.name
        assert read(path)["plan_sha256"] == report["plan_sha256"]
        for mode in MODES:
            key = f"split-{seed}/{mode}/full"
            assert hashes[key + ".lgb.txt"] == read(PRIOR / (key + ".json"))["model_sha256"]


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("scope", ["fit", "holdout"])
def test_all_robot_histories(index, scope):
    pair = read(PRIOR / "paired_counts.json")["partitions"][index]
    seed = pair["split_seed"]
    old = pair["by_robot"] if scope == "holdout" else {r: v["paired_counts"] for r, v in pair["fit"]["by_robot"].items()}
    result = read(ROOT / f"split-{seed}.json")
    target = read(ROOT / "run_plan.json")["class_order"].index("E-RBT-N")
    cell = result[scope]
    assert result["split_seed"] == seed and cell["full_matrices_verified"]
    assert cell["verified_pairs"] == sum(map(len, old.values())) and cell["robots"] == len(old)
    assert cell["rows"] == sum(row[-1] for rows in old.values() for row in rows)
    focus = {r: [v for v in rows if target in v[:3]] for r, rows in old.items()}
    focus = {r: v for r, v in focus.items() if v}
    selected = [v for rows in focus.values() for v in rows]
    assert cell["actual_target"] == sum(n for y, b, c, n in selected if y == target)
    assert cell["called_by_either"] == sum(n for y, b, c, n in selected if target in (b, c))
    assert cell["intersection"] == sum(n for y, b, c, n in selected if y == target and target in (b, c))
    assert cell["union"] == sum(v[-1] for v in selected)
    assert cell["union"] == cell["actual_target"] + cell["called_by_either"] - cell["intersection"]
    for axis, mode in enumerate(MODES, 1):
        robots = cell["by_mode"][mode]
        assert robots.keys() == focus.keys()
        for robot, history in robots.items():
            expected, last = Counter(), Counter()
            for row in focus[robot]:
                expected[row[0], row[axis]] += row[-1]
                last[row[0], -1] += row[-1]
            end = 0
            for start, stop, hist in history:
                assert start == end + 1 and start <= stop <= 80 and hist
                end = stop
                before, after = Counter(), Counter()
                for row in hist:
                    assert all(type(v) is int for v in row)
                    y, w, rank, tied, rival, shared, gap, prev, count = row
                    assert 0 <= y < 9 and 0 <= w < 9 and 0 <= rival < 9 and y != rival
                    assert 1 <= rank <= 9 and tied in (0, 1) and shared in (0, 1)
                    assert -4 <= gap <= 4 and count > 0
                    assert (rank == 1) == (gap >= 0)
                    assert (rank == 1 and tied == 1) == (gap == 0)
                    assert w == (y if gap > 0 else rival if gap < 0 else min(y, rival))
                    before[y, prev] += count
                    after[y, w] += count
                assert before == last
                if stop > start:
                    assert before == after
                last = after
            assert end == 80 and last == expected


@pytest.mark.parametrize("seed,fit_n,held_n", [(100, 19, 5), (2026, 20, 4)])
def test_reported_rounds(seed, fit_n, held_n):
    split = read(ROOT / f"split-{seed}.json")
    names = read(ROOT / "run_plan.json")["class_order"]
    target, normal = names.index("E-RBT-N"), names.index("정상")

    def count(scope, mode, t, actual, predicted):
        histories = split[scope]["by_mode"][mode].values()
        return sum(row[-1] for spans in histories for start, end, hist in spans if start <= t <= end
                   for row in hist if row[:2] == [actual, predicted])

    for t in range(1, 81):
        assert count("holdout", "control", t, target, target) == held_n
        assert count("holdout", "child160", t, target, target) == 0
        change = int(seed == 2026 and t >= 5)
        assert count("holdout", "child160", t, target, normal) == held_n - change
        assert count("holdout", "child160", t, target, names.index("E-ENV-O")) == change
        fp = int(seed == 2026 and (59 <= t <= 61 or t >= 65))
        assert count("holdout", "child160", t, normal, target) == fp
    assert count("fit", "child160", 1, target, target) == 0
    assert count("fit", "child160", 80, target, target) == fit_n - 2
    assert count("fit", "control", 80, target, target) == fit_n - 1
    for scope in ("fit", "holdout"):
        for mode in MODES:
            for spans in split[scope]["by_mode"][mode].values():
                assert all(row[3] == row[5] == 0 for _, _, hist in spans for row in hist)
