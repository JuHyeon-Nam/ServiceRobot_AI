"""Independent arithmetic checks on public counts; no classifier or private data required."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import pytest

EXP = Path(__file__).resolve().parents[1] / "docs/experiments"
OLD = EXP / "diagnosis-leaf-budget-20261225"
ROOT = EXP / "diagnosis-score-ranks-20261226"
MODES = ("control", "leaves31")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_score_evidence_and_fixed_scope():
    plan = read(ROOT / "run_plan.json")
    report = read(ROOT / "score_ranks_report.json")
    old = read(OLD / "run_plan.json")
    lineage = plan["lineage_sha256"]
    events = [json.loads(line) for line in (ROOT / "training_events.jsonl").read_bytes().splitlines()]
    assert [x["event"] for x in events] == ["audit_started", "partition_completed", "partition_completed", "audit_completed"]
    assert events[0]["plan_sha256"] == report["plan_sha256"] == sha(ROOT / "run_plan.json")
    assert events[-1]["report_sha256"] == sha(ROOT / "score_ranks_report.json")
    for obj in (plan, report):
        assert obj["diagnostic_only"] and not any(obj[k] for k in (
            "model_trained", "official_validation_read", "operating_model_evaluated", "threshold_changed", "automatic_promotion"))
    assert report["input_hashes_unchanged"]
    assert plan["rule"]["axes"] == list(MODES)
    assert plan["rule"]["absolute_gap_upper_inclusive"] == [0.01, 0.1, 0.5, 1.0]
    assert plan["class_order"] == old["class_order"] and plan["feature_policy"] == old["feature_policy"]
    assert all(lineage[k] == v for k, v in old["lineage_sha256"].items())
    assert lineage["audit_leaf_pairs.py"] == read(OLD / "paired_counts.json")["script_sha256"]
    for k, digest in lineage.items():
        if k.startswith("published/"):
            rel = k.removeprefix("published/")
            assert lineage["local/" + rel] == digest == sha(OLD / rel)
    assert [p["split_seed"] for p in plan["partitions"]] == [100, 2026]
    for part, prior, item, event in zip(plan["partitions"], old["partitions"], report["completed_partitions"],
                                         events[1:-1], strict=True):
        assert all(prior[k] == v for k, v in part.items())
        assert all(event[k] == v for k, v in item.items())
        assert item["stable_sort_verified"] and item["metrics_and_pairs_reproduced"]
        assert item["windows"] == part["holdout_rows"]
        assert item["report_sha256"] == sha(ROOT / item["report_file"])
        child = read(ROOT / item["report_file"])
        assert child["plan_sha256"] == report["plan_sha256"]
        assert part["split_seed"] == item["split_seed"] == child["split_seed"]
        assert item["new_miss"] == child["transitions"]["new_miss"]["windows"]
        for mode in MODES:
            sub = f"split-{part['split_seed']}/{mode}"
            assert lineage[sub + "/full.lgb.txt"] == read(OLD / sub / "full.json")["model_sha256"]


def state(a, b, c, normal):
    if a == normal:
        if b == normal:
            return "both_normal" if c == normal else "new_alarm"
        return "resolved_alarm" if c == normal else "both_alarmed"
    if b == normal:
        return "both_missed" if c == normal else "resolved_miss"
    return "new_miss" if c == normal else "both_detected"


@pytest.mark.parametrize("index", [0, 1])
def test_every_cell_and_transition(index):
    old = read(OLD / "paired_counts.json")
    normal = old["class_order"].index("정상")
    prior = old["partitions"][index]
    out = read(ROOT / f"split-{prior['split_seed']}.json")
    groups = defaultdict(list)
    assert set(out["by_robot"]) == set(prior["by_robot"])
    for robot, cells in out["by_robot"].items():
        assert [v["axes"] for v in cells] == prior["by_robot"][robot]
        for cell in cells:
            a, b, c, n = cell["axes"]
            assert cell["state"] == state(a, b, c, normal)
            groups[cell["state"]].append(cell)
            for mode, winner in zip(MODES, (b, c)):
                row = cell[mode]
                assert set(row) == {"gap", "sole", "tied", "leading_fault"}
                for k, values in row.items():
                    assert len(values) == (10 if k == "leading_fault" else 9)
                    assert all(type(v) is int and v >= 0 for v in values)
                # These recorded scores have no truth, leading-fault or normal-top ties.
                assert sum(row["tied"]) == row["leading_fault"][-1] == row["gap"][4] == 0
                assert sum(row["gap"]) == sum(row["sole"]) == sum(row["leading_fault"]) == n
                assert row["leading_fault"][normal] == 0
                assert row["sole"][0] == (n if winner == a else 0)
                if winner == normal:
                    assert sum(row["gap"][5:]) == n
                    if a != normal:
                        assert row["sole"][1] == row["leading_fault"][a]
                else:
                    assert sum(row["gap"][:4]) == n and row["leading_fault"][winner] == n
    transitions = out["transitions"]
    assert set(groups) == set(transitions)
    for k, cells in groups.items():
        summary = transitions[k]
        assert summary["windows"] == sum(c["axes"][3] for c in cells)
        for axis, mode in enumerate(MODES, 1):
            totals = summary[mode]
            for metric in ("sole", "tied", "gap", "leading_fault"):
                assert totals[metric] == [sum(bin_) for bin_ in zip(*(c[mode][metric] for c in cells), strict=True)]
            misses = [c for c in cells if c["axes"][0] != normal and c["axes"][axis] == normal]
            n = sum(c["axes"][3] for c in misses)
            second = sum(c[mode]["leading_fault"][c["axes"][0]] for c in misses)
            assert totals["normal_top_tie"] == totals["true_shared_second"] == 0
            assert (totals["misses"], totals["true_sole_second"], totals["behind_other_fault"]) == (n, second, n - second)
            assert totals["sole_second_rate"] == (second / n if n else None)
    full = prior["sensitivity"]["full"]
    assert sum(v["windows"] for v in transitions.values()) == full["rows"]
    for key, old_key in (("new_miss", "miss_new"), ("resolved_miss", "miss_resolved"),
                         ("new_alarm", "false_alarm_new"), ("resolved_alarm", "false_alarm_resolved")):
        assert transitions[key]["windows"] == full["transitions"][old_key]
    assert transitions["resolved_miss"]["leaves31"]["sole"][0] == full["transitions"]["miss_resolved_to_correct_type"]
    for mode in MODES:
        assert sum(v[mode]["misses"] for v in transitions.values()) == full[mode]["fault_miss_rows"]


@pytest.mark.parametrize("seed,lost,already_wrong", [(100, 5, 135), (2026, 9, 59)])
def test_new_miss_rank_is_not_fault_type_loss(seed, lost, already_wrong):
    out = read(ROOT / f"split-{seed}.json")
    names = read(ROOT / "run_plan.json")["class_order"]
    cells = [c for rows in out["by_robot"].values() for c in rows if c["state"] == "new_miss"]
    assert sum(c["axes"][3] for c in cells if c["axes"][0] == c["axes"][1]) == lost
    assert sum(c["axes"][3] for c in cells if c["axes"][0] != c["axes"][1]) == already_wrong
    for cell in cells:
        a, b, _, n = cell["axes"]
        scores = cell["leaves31"]
        assert scores["leading_fault"][b] == n
        if a == b:
            assert scores["sole"][1] == n
        else:
            assert sum(scores["sole"][2:]) == n
            if seed == 2026:
                assert (names[a], names[b]) == ("E-INF-A", "E-INF-E")
                assert scores["sole"][8] == cell["control"]["sole"][8] == n
