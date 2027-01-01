"""Independent checks on published counts only, without sensor rows or model files."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "docs/experiments/diagnosis-small-child-20261231"
HERE = ROOT / "docs/experiments/diagnosis-e-runs-20270101"
TARGET, OTHER, NORMAL = FOCUS = ("E-INF-E", "E-INF-A", "정상")


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def test_plan_and_public_chain():
    plan = read(HERE / "run_plan.json")
    report = read(HERE / "e_runs_report.json")
    events = [json.loads(line) for line in (HERE / "training_events.jsonl").read_bytes().splitlines()]
    assert [row["event"] for row in events] == [
        "audit_started", "partition_completed", "partition_completed", "audit_completed"]
    assert report["plan_sha256"] == sha(HERE / "run_plan.json") == events[0]["plan_sha256"]
    assert report["input_hashes_unchanged"] and events[-1]["report_sha256"] == sha(HERE / "e_runs_report.json")
    for obj in (plan, report):
        assert obj["diagnostic_only"]
        assert not any(obj[k] for k in ("model_trained", "official_validation_read", "operating_model_evaluated",
                                         "threshold_changed", "automatic_promotion"))
    old = read(OLD / "run_plan.json")
    for key in ("class_order", "modes", "partitions", "rounds", "run_rule", "feature_policy"):
        assert plan[key] == old[key]
    assert plan["rule"]["actual"] == list(FOCUS)
    assert plan["rule"]["prediction_bins"] == [TARGET, NORMAL, "other_fault"]
    assert plan["rule"]["max_gap_ns"] == 60_000_000_000
    hashes = plan["lineage_sha256"]
    assert all(hashes[key] == digest for key, digest in old["lineage_sha256"].items())
    for name in ("audit_small_child.py", "audit_e_runs.py", "diagnosis_e_runs.py"):
        assert hashes[name] == sha(ROOT / "src" / name)
    for key, digest in hashes.items():
        if key.startswith("recorded/"):
            name = key.removeprefix("recorded/")
            assert digest == hashes["saved/" + name] == sha(OLD / name)
    for name in ("child_report.json", "run_plan.json", "paired_counts.json"):
        assert hashes["recorded/" + name] == sha(OLD / name)
    for seed, item, event in zip((100, 2026), report["completed_partitions"], events[1:-1], strict=True):
        assert item["split_seed"] == seed and all(event[k] == v for k, v in item.items())
        file = HERE / f"split-{seed}.json"
        assert item["report_file"] == file.name and sha(file) == item["report_sha256"]
        assert read(file)["plan_sha256"] == report["plan_sha256"]
        assert item["metrics_verified"] and item["window_pairs_verified"] and item["runs_verified"]
        for mode in ("control", "child20"):
            prefix = f"split-{seed}/{mode}/"
            assert hashes[prefix + "full.lgb.txt"] == read(OLD / prefix / "full.json")["model_sha256"]


def matrices(block):
    seen = set()
    for *row, multiplicity in block["histogram"]:
        assert len(row) == 9 and tuple(row) not in seen
        seen.add(tuple(row))
        assert all(type(v) is int and v >= 0 for v in row) and sum(row)
        assert type(multiplicity) is int and 0 < multiplicity <= block["runs"]
        for _ in range(multiplicity):
            yield np.asarray(row).reshape(3, 3)


def check(block, rows, reference):
    assert len(rows) == block["runs"] == reference["runs"]
    assert sum(int(row.sum()) for row in rows) == block["windows"] == reference["windows"]
    np.testing.assert_array_equal(sum(rows), block["prediction_pairs"])
    control = [int(r[0].sum() - r[0, 0]) for r in rows]
    candidate = [int(r[:, 0].sum() - r[0, 0]) for r in rows]
    assert sum(a > 0 and b > 0 for a, b in zip(control, candidate)) == block["bidirectional_runs"]
    assert sum(a + b > 0 for a, b in zip(control, candidate)) == block["change_runs"]
    for key, counts in (("control_only", control), ("child20_only", candidate),
                        ("both", [int(r[0, 0]) for r in rows]),
                        ("neither", [int(r[1:, 1:].sum()) for r in rows])):
        cell = block[key]
        positive = sorted(x for x in counts if x)
        assert sum(counts) == cell["windows"] and len(positive) == cell["runs"]
        assert positive[:-4:-1] == cell["top3_counts"]
        assert cell["top3_share"] == (sum(positive[-3:]) / sum(counts) if positive else None)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("actual", FOCUS)
def test_reconcile_robots_and_aggregate_with_december_counts(index, actual):
    paired = read(OLD / "paired_counts.json")
    names, prior = paired["class_order"], paired["partitions"][index]
    data = read(HERE / f"split-{prior['split_seed']}.json")
    assert data["split_seed"] == prior["split_seed"]
    for field in ("windows", "runs"):
        assert data["holdout_" + field] == sum(v[field] for v in prior["runs"]["overall"].values())
    group = data["by_actual"][actual]
    robots = prior["runs"]["by_robot"]
    assert set(group["by_robot"]) == {r for r in robots if actual in robots[r]["by_class"]}
    combined = []
    bins = [0 if name == TARGET else 1 if name == NORMAL else 2 for name in names]
    for robot, block in group["by_robot"].items():
        rows = list(matrices(block))
        expected = np.zeros((3, 3), dtype=int)
        for y, b, c, n in prior["by_robot"][robot]:
            if names[y] == actual:
                expected[bins[b], bins[c]] += n
        np.testing.assert_array_equal(expected, block["prediction_pairs"])
        check(block, rows, robots[robot]["by_class"][actual])
        combined.extend(rows)
    check(group, combined, prior["runs"]["by_class"][actual])


@pytest.mark.parametrize("seed,actual,robot,expected", [
    (100, TARGET, "배송로봇03", (38, 3, 1, 409)),
    (100, TARGET, "배송로봇01", (0, 0, 0, 233)),
    (2026, TARGET, "배송로봇02", (5, 0, 0, 2)),
    (2026, TARGET, "배송로봇04", (0, 0, 0, 5)),
    (2026, NORMAL, "배송로봇02", (60, 5, 0, 231)),
    (2026, OTHER, "배송로봇02", (34, 0, 0, 109)),
])
def test_at_least_one_e_decision_per_run(seed, actual, robot, expected):
    # A pair of E decisions in one run need not occur on the same window.
    block = read(HERE / f"split-{seed}.json")["by_actual"][actual]["by_robot"][robot]
    counts = np.zeros((2, 2), dtype=int)
    for m in matrices(block):
        counts[int(m[0].sum() == 0), int(m[:, 0].sum() == 0)] += 1
    assert tuple(counts.ravel()) == expected
