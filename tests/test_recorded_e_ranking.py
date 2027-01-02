"""Reconstruct the published robot metrics from counts, without model scores."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "docs/experiments/diagnosis-e-ranking-20270102"
RUNS = ROOT / "docs/experiments/diagnosis-e-runs-20270101"
OLD = ROOT / "docs/experiments/diagnosis-small-child-20261231"
E, NORMAL, A = "E-INF-E", "정상", "E-INF-A"
MODES = ("control", "child20")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_plan_and_frozen_chain():
    plan = read(HERE / "run_plan.json")
    report = read(HERE / "e_ranking_report.json")
    log = [json.loads(line) for line in (HERE / "training_events.jsonl").read_bytes().splitlines()]
    assert [v["event"] for v in log] == ["audit_started", "holdout_verified", "holdout_verified",
                                          "partition_completed", "partition_completed", "audit_completed"]
    assert report["plan_sha256"] == log[0]["plan_sha256"] == sha(HERE / "run_plan.json")
    assert log[-1]["report_sha256"] == sha(HERE / "e_ranking_report.json")
    assert report["input_hashes_unchanged"]
    for obj in (plan, report):
        assert obj["diagnostic_only"]
        assert not any(obj[k] for k in ("model_trained", "official_validation_read", "operating_model_evaluated",
                                         "threshold_changed", "automatic_promotion"))
    old = read(RUNS / "run_plan.json")
    assert plan["rule"]["positive"] == E and plan["rule"]["negatives"] == ["rest", NORMAL, A]
    assert plan["modes"] == list(MODES)
    for k in ("class_order", "run_rule", "partitions", "feature_policy", "rounds", "threads", "modes"):
        assert old[k] == plan[k]
    hashes = plan["lineage_sha256"]
    assert all(hashes[k] == digest for k, digest in old["lineage_sha256"].items())
    for script in ("audit_e_ranking.py", "diagnosis_e_ranking.py"):
        assert hashes[script] == sha(ROOT / "src" / script)
    for name in ("run_plan.json", "e_runs_report.json", "split-100.json", "split-2026.json"):
        assert hashes["runs/" + name] == hashes["local_runs/" + name] == sha(RUNS / name)
    for seed, event, row, item in zip((100, 2026), log[1:3], log[3:5], report["completed_partitions"], strict=True):
        previous = read(RUNS / f"split-{seed}.json")
        assert seed == event["split_seed"] == item["split_seed"]
        assert all(row[k] == v for k, v in item.items())
        assert (event["windows"], event["runs"]) == (previous["holdout_windows"], previous["holdout_runs"])
        assert item["holdout_verified"] and item["paired_runs_verified"]
        assert item["report_file"] == f"split-{seed}.json"
        result = read(HERE / item["report_file"])
        assert result["split_seed"] == seed and result["plan_sha256"] == report["plan_sha256"]
        assert item["report_sha256"] == sha(HERE / item["report_file"])
        assert result["blocks_file"] == f"blocks-{seed}.csv"
        assert result["blocks_sha256"] == sha(HERE / result["blocks_file"])


def rebuild(blocks, offset, p, n, cell):
    assert (cell["positive_windows"], cell["negative_windows"]) == (p, n)
    assert cell["positive_fraction"] == p / (p + n)
    # Give each positive block its own ordinal. Compress all strictly
    # intermediate negative scores to one ordinal; they cannot affect ordering.
    truth, order, weights = [], [], []
    processed, negative_seen, wins, ties = 0, 0, 0, 0
    for repeat, size, *values in blocks:
        higher, same = values[offset:offset + 2]
        for _ in range(repeat):
            assert negative_seen <= higher <= higher + same <= n
            truth.extend([0, 1, 0])
            order.extend([1 - processed, -processed, -processed])
            weights.extend([higher - negative_seen, size, same])
            negative_seen = higher + same
            wins += size * (n - negative_seen)
            ties += size * same
            processed += 2
    truth.append(0)
    order.append(-processed)
    weights.append(n - negative_seen)
    assert sum(weights) == p + n
    assert (cell["wins"], cell["ties"], cell["losses"]) == (wins, ties, p * n - wins - ties)
    if not n:
        assert all(cell[k] is None for k in ("roc_auc", "average_precision", "tie_rate"))
        return
    assert cell["tie_rate"] == ties / (p * n)
    for key, score in (("roc_auc", roc_auc_score), ("average_precision", average_precision_score)):
        expected = score(truth, order, sample_weight=weights)
        assert cell[key] == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("negative,offset", [("rest", 0), (NORMAL, 2), (A, 4)])
def test_robot_ranking_from_original_support_and_new_counts(index, negative, offset):
    prior = read(OLD / "paired_counts.json")["partitions"][index]
    plan = read(HERE / "run_plan.json")
    seed = prior["split_seed"]
    data = read(HERE / f"split-{seed}.json")
    roster = read(RUNS / f"split-{seed}.json")["by_actual"][E]["by_robot"]
    assert sorted(roster) == plan["robots"][str(seed)] == sorted(data["by_robot"])
    assert len(roster) == 2
    tables = defaultdict(list)
    with (HERE / data["blocks_file"]).open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        assert next(reader) == plan["rule"]["columns"] == [
            "robot", "mode", "repeat", "positive", "rest_above", "rest_tied",
            "normal_above", "normal_tied", "a_above", "a_tied"]
        for robot, mode, *values in reader:
            assert len(values) == 8 and all(s.isdecimal() for s in values)
            row = list(map(int, values))
            assert row[0] > 0 and row[1] > 0
            assert row[2] >= row[4] + row[6] and row[3] >= row[5] + row[7]
            tables[robot, mode].append(row)
    assert set(tables) == {(r, m) for r in roster for m in MODES}
    item = read(HERE / "e_ranking_report.json")["completed_partitions"][index]
    assert sum(map(len, tables.values())) == item["block_rows"]
    for robot, result in data["by_robot"].items():
        ref = prior["runs"]["by_robot"][robot]["by_class"]
        neg = [v for k, v in ref.items() if k != E and negative in ("rest", k)]
        p, n = ref[E]["windows"], sum(v["windows"] for v in neg)
        comparison = result["comparisons"][negative]
        assert comparison["positive_runs"] == ref[E]["runs"]
        assert comparison["negative_runs"] == sum(v["runs"] for v in neg)
        for mode in MODES:
            assert result["correct_type_windows"][mode] == ref[E][mode]["correct_type_windows"]
            blocks = tables[robot, mode]
            assert sum(r[0] * r[1] for r in blocks) == p
            rebuild(blocks, offset, p, n, comparison[mode])
