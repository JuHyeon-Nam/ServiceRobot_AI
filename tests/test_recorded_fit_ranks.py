"""Reconcile public fit counts without any private weights, labels or sensor arrays."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

EXP = Path(__file__).resolve().parents[1] / "docs/experiments"
ROOT = EXP / "diagnosis-fit-ranks-20261227"
HELD = EXP / "diagnosis-score-ranks-20261226"
LEAF = EXP / "diagnosis-leaf-budget-20261225"
RUNS = EXP / "diagnosis-fit-runs-20261217"
MODES = ("control", "leaves31")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def test_fit_replay_lineage():
    plan, report = read(ROOT / "run_plan.json"), read(ROOT / "fit_ranks_report.json")
    events = [json.loads(line) for line in (ROOT / "training_events.jsonl").read_bytes().splitlines()]
    assert [r["event"] for r in events] == ["audit_started", "partition_completed", "partition_completed", "audit_completed"]
    assert events[0]["plan_sha256"] == report["plan_sha256"] == sha(ROOT / "run_plan.json")
    assert events[-1]["report_sha256"] == sha(ROOT / "fit_ranks_report.json")
    for obj in (plan, report):
        assert obj["diagnostic_only"] and obj["fit_only"]
        assert not any(obj[k] for k in ("model_trained", "holdout_repredicted", "official_validation_read",
                                         "out_of_sample_evaluation", "operating_model_evaluated",
                                         "threshold_changed", "automatic_promotion"))
    assert report["input_hashes_unchanged"] and plan["batch_rows"] == 4096 and plan["prediction_threads"] == 2
    prior, training = read(HELD / "run_plan.json"), read(LEAF / "run_plan.json")
    hashes = plan["lineage_sha256"]
    assert all(hashes[k] == v for k, v in prior["lineage_sha256"].items())
    assert plan["class_order"] == prior["class_order"] == training["class_order"]
    assert plan["feature_policy"] == training["feature_policy"] and plan["rule"]["weighting"] == "none"
    for key in ("axes", "score", "winner", "ties", "true_rank", "cell_axes"):
        assert plan["rule"][key] == prior["rule"][key]
    for name in ("run_plan.json", "score_ranks_report.json", "split-100.json", "split-2026.json"):
        assert hashes["held/" + name] == sha(HELD / name)
    assert [p["split_seed"] for p in plan["partitions"]] == [100, 2026]
    for part, old, item, event in zip(plan["partitions"], training["partitions"], report["completed_partitions"],
                                      events[1:-1], strict=True):
        seed = part["split_seed"]
        assert all(old[k] == v for k, v in part.items())
        assert set(part["fit_assets"]).isdisjoint(part["holdout_assets"])
        assert part["fit_rows"] + part["holdout_rows"] == 807665
        assert hashes[f"audit_split_{seed}"] == sha(RUNS / f"split-{seed}.json")
        for mode in MODES:
            key = f"split-{seed}/{mode}/"
            assert hashes[key + "full.lgb.txt"] == read(LEAF / key / "full.json")["model_sha256"]
        assert all(event[k] == v for k, v in item.items())
        assert item["stable_sort_verified"] and item["confusion_matrices_verified"]
        assert item["fit_windows"] == part["fit_rows"] and item["robots"] == len(part["fit_assets"]) == 18
        child = ROOT / item["report_file"]
        assert item["report_sha256"] == sha(child) and read(child)["plan_sha256"] == report["plan_sha256"]
        assert read(child)["split_seed"] == item["split_seed"] == seed


@pytest.mark.parametrize("index", [0, 1])
def test_robot_counts_matrices_and_rank_totals(index):
    plan = read(ROOT / "run_plan.json")
    names, part = plan["class_order"], plan["partitions"][index]
    split = f"split-{part['split_seed']}.json"
    prior, result = read(RUNS / split), read(ROOT / split)
    assert sorted(result["by_robot"]) == sorted(prior["by_robot"]) == part["fit_assets"]
    support = np.zeros((len(names), len(part["fit_assets"])), dtype="<i8")
    totals = Counter()
    for j, robot in enumerate(part["fit_assets"]):
        cells = result["by_robot"][robot]
        expected = prior["by_robot"][robot]["by_class"]
        assert set(cells["by_class"]) == set(expected)
        pairs = cells["paired_counts"]
        assert len({tuple(row[:3]) for row in pairs}) == len(pairs)
        for a, b, c, n in pairs:
            assert all(type(v) is int and 0 <= v < len(names) for v in (a, b, c))
            assert type(n) is int and n > 0
            support[a, j] += n
            totals[a, b, c] += n
        for i, label in enumerate(names):
            n = expected[label]["rows"] if label in expected else 0
            assert support[i, j] == n
            if not n:
                continue
            cell = cells["by_class"][label]
            assert cell["windows"] == n
            for axis, mode in enumerate(MODES, 1):
                sole, tied = cell[mode]["sole"], cell[mode]["tied"]
                assert len(sole) == len(tied) == len(names)
                assert all(type(v) is int and v >= 0 for v in sole + tied)
                assert sum(sole + tied) == n
                hits = sum(row[3] for row in pairs if row[0] == i == row[axis])
                assert sole[0] <= hits <= sole[0] + tied[0]
    assert hashlib.sha256(support.tobytes()).hexdigest() == part["fit_counts_sha256"]
    assert sum(totals.values()) == result["windows"] == part["fit_rows"]
    for axis, mode in enumerate(MODES, 1):
        cm = [[sum(n for key, n in totals.items() if key[0] == i and key[axis] == k)
               for k in range(len(names))] for i in range(len(names))]
        assert cm == result["confusion_matrix"][mode]
        for i, label in enumerate(names):
            total = result["by_class"][label]
            assert total["windows"] == sum(cm[i])
            for key in ("sole", "tied"):
                vectors = [r["by_class"][label][mode][key] for r in result["by_robot"].values()
                           if label in r["by_class"]]
                assert [sum(col) for col in zip(*vectors, strict=True)] == total[mode][key]


@pytest.mark.parametrize("seed,fit_hits,held_hits", [
    (100, [(3143, 3137), (330, 330)], [(1, 1), (462, 503)]),
    (2026, [(1, 1), (13861, 13826)], [(0, 0), (143, 138)]),
])
def test_fit_and_held_hits_are_separate(seed, fit_hits, held_hits):
    split = f"split-{seed}.json"
    fit, held = read(ROOT / split), read(HELD / split)
    names = read(ROOT / "run_plan.json")["class_order"]
    assert set(fit["by_robot"]).isdisjoint(held["by_robot"])
    for label, trained, withheld in zip(("E-INF-A", "E-INF-E"), fit_hits, held_hits, strict=True):
        i = names.index(label)
        rows = [cell for cells in held["by_robot"].values() for cell in cells if cell["axes"][0] == i]
        assert tuple(fit["confusion_matrix"][mode][i][i] for mode in MODES) == trained
        assert tuple(sum(r["axes"][3] for r in rows if r["axes"][k] == i) for k in (1, 2)) == withheld
        if label == "E-INF-A" and seed == 2026:
            assert fit["by_class"][label]["windows"] == 1
            assert sum(r["axes"][3] for r in rows) == 3147
            for mode in MODES:
                assert sum(r[mode]["sole"][8] for r in rows) == 3108
