"""Synthetic fit-only rank, feature-contract and provenance checks."""
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import audit_sensor_ranks as audit
import diagnosis_sensor_ranks as ranks
from benchmark_centered import array_hash, spec_hash
from diagnosis_fit_runs import summarize_fit
from diagnosis_sensor_ranks import FAULT, NORMAL

NAMES = [FAULT, NORMAL, "other"]


@pytest.mark.parametrize("fault,normal", [
    ([], []), ([], [1]), ([2], []), ([1], [1]), ([0, -0.0], [-0.0, 0]),
    ([2, 2], [3]), ([2], [-2, -1]), ([1, 2, 2, -1], [2, 0, 2, -1, -1]),
    ([1, np.nextafter(np.float32(1), np.float32(2))], [1]),
])
def test_exhaustive_direction_ties_and_missing_groups(fault, normal):
    f, n = (np.array(x, dtype=np.float32) for x in (fault, normal))
    result = ranks.compare_column(f, n)
    ranks._crosscheck(f, n, result)
    greater = sum(int(a > b) for a, b in product(f, n))
    less = sum(int(a < b) for a, b in product(f, n))
    pairs = len(f) * len(n)
    assert result["pairs"] == pairs
    assert (result["greater"], result["less"], result["equal"]) == (greater, less, pairs - greater - less)
    assert result["signed_effect"] == ((greater - less) / pairs if pairs else None)
    for key, v in (("fault", fault), ("normal", normal)):
        if v:
            assert result[key]["constant"] == (len(set(v)) == 1)
            assert result[key]["median"] == np.median(np.asarray(v, dtype=float))
        else:
            assert result[key] is None


def test_quartiles_and_int64_without_cartesian_product():
    f = np.array([-2, 0, 1, 4], dtype="f4")
    n = np.ones(4, dtype="f4")
    row = ranks.compare_column(f, n)
    assert row["fault"] == dict(q1=-0.5, median=0.5, q3=1.75, constant=False)
    ranks._crosscheck(f, n, row)
    row = ranks.compare_column(np.ones(70000, dtype="f4"), np.zeros(80000, dtype="f4"))
    assert row["greater"] == 5_600_000_000 and row["signed_effect"] == 1


@pytest.mark.parametrize("v", [np.array([1.]), np.zeros((2, 2), dtype="f4"), np.array([True]),
                                np.array([np.inf], dtype="f4"), np.array([np.nan], dtype="f4")])
def test_invalid_feature_input(v):
    with pytest.raises(ValueError, match="float32"):
        ranks.compare_column(v, np.zeros(1, dtype="f4"))


def example():
    y = np.array([0, 1, 2, 0, 0, 1, 1, 0, 1])
    groups = np.array(list("aabaaabbc"))
    rng = np.random.default_rng(3)
    return dict(y=y, groups=groups, X=rng.normal(size=(9, 30, 7)).astype("f4"),
                S=rng.normal(size=(9, 9)).astype("f4"),
                target_times=np.array([f"2026-01-01T00:00:0{i}Z" for i in range(9)]))


def split(data):
    ids = np.arange(8)
    names = NAMES
    labels, groups = data["y"][ids], data["groups"][ids]
    assets, codes = np.unique(groups, return_inverse=True)
    runs = summarize_fit(labels, groups, data["target_times"][ids], names)
    table = {}
    for name, overall in runs["by_class"].items():
        table[name] = {"rows": overall["rows"], "per_robot": {
            r: row["by_class"][name].copy() for r, row in runs["by_robot"].items() if name in row["by_class"]}}
    counts = np.zeros((3, 2), dtype=int)
    np.add.at(counts, (labels, codes), 1)
    part = dict(fit_assets=assets.tolist(), holdout_assets=["c"], fit_rows=8, holdout_rows=1,
                fit_index_sha256=array_hash(ids), holdout_index_sha256=array_hash(np.array([8])),
                fit_labels_sha256=array_hash(labels), fit_assets_sha256=spec_hash(assets.tolist()),
                fit_robot_codes_sha256=array_hash(codes), fit_counts_sha256=array_hash(counts),
                fit_contributions=table, split_seed=100)
    return part, {**runs, "split_seed": 100}


def test_fit_only_complete_channel_set_and_batch_order(monkeypatch):
    data = example()
    part, runs = split(data)
    info, ids = audit.prepare_fit(data, part, runs, NAMES)
    before = audit._partition(data, ids, info, NAMES)
    assert set(before) == {"a", "b"}
    assert (before["a"]["fault_rows"], before["a"]["normal_rows"]) == (3, 2)
    assert (before["b"]["fault_rows"], before["b"]["normal_rows"]) == (1, 1)
    assert len(before["a"]["columns"]) == 15
    # Held data, another label, x/y coordinates and static context must not influence the contrast.
    data["X"][[2, 8]] = np.nan
    data["X"][:, :, 2:4] = 987
    data["S"].fill(99)
    data["y"][8] = 0
    monkeypatch.setattr(ranks.pdm_runtime, "FEATURE_BATCH_ROWS", 1)
    assert audit.prepare_fit(data, part, runs, NAMES)[0] == info
    assert audit._partition(data, ids, info, NAMES) == before


def test_linear_history_and_absent_normal():
    data = example()
    data["X"][0] = np.arange(30)[:, None] * np.arange(1, 8)
    result = ranks.compare_robot(data, np.array([0]), NAMES)
    assert result["missing_groups"] == [NORMAL]
    for i, key in enumerate(ranks.CHANNELS):
        scale = ranks.DYNAMIC[i] + 1
        assert result["columns"]["mean." + key]["fault"]["median"] == 14.5 * scale
        assert result["columns"]["last10_minus_first10." + key]["fault"]["median"] == 20 * scale
    assert all(v["signed_effect"] is None for v in result["columns"].values())


@pytest.mark.parametrize("indices", [[], [1, 0], [0, 0], [0, 2], [9], [-1], [1.0]])
def test_invalid_or_mixed_robot_rows(indices):
    with pytest.raises(ValueError):
        ranks.compare_robot(example(), indices, NAMES)


@pytest.mark.parametrize("key", ["fit_index_sha256", "fit_labels_sha256", "fit_robot_codes_sha256",
                                  "fit_counts_sha256", "fit_assets_sha256", "holdout_index_sha256"])
def test_changed_membership_hash_rejected(key):
    data = example()
    part, runs = split(data)
    part[key] = "wrong"
    with pytest.raises(ValueError):
        audit.prepare_fit(data, part, runs, NAMES)


def test_reject_changed_runs_and_bad_feature_contract(monkeypatch):
    data = example()
    part, runs = split(data)
    runs["by_robot"]["a"]["by_class"][FAULT]["runs"] += 1
    with pytest.raises(ValueError, match="run distributions"):
        audit.prepare_fit(data, part, runs, NAMES)
    make = ranks.pdm_runtime.make_feature_matrix

    def corrupt(*args):
        matrix = make(*args)
        matrix[:, 164] += 1
        return matrix

    monkeypatch.setattr(ranks.pdm_runtime, "make_feature_matrix", corrupt)
    with pytest.raises(ValueError, match="sensor columns"):
        ranks.compare_robot(data, [0, 1], NAMES)


@pytest.mark.parametrize("mutate", [False, True])
def test_run_persistence_and_failure(tmp_path, monkeypatch, mutate):
    data = example()
    part, runs = split(data)
    info, ids = audit.prepare_fit(data, part, runs, NAMES)
    paths = {"training_windows": tmp_path / "tiny.npz"}
    np.savez(paths["training_windows"], **data)
    hashes = audit._hashes(paths)
    monkeypatch.setattr(audit, "_inputs", lambda _: (paths, hashes, {"class_order": NAMES}))
    monkeypatch.setattr(audit, "_prepare", lambda *_: ([info], {100: ids}, (data["y"], data["groups"])))
    output = tmp_path / "experiment"
    if mutate:
        info["robots"]["b"]["robot_index_sha256"] = "changed"
        with pytest.raises(ValueError, match="robot order"):
            audit.audit(tmp_path / "data", output)
        assert not (output / "sensor_ranks_report.json").exists()
        assert "audit_failed" in (output / "training_events.jsonl").read_text()
    else:
        report = audit.audit(tmp_path / "data", output)
        assert report["completed_partitions"][0]["checked_columns"] == 30
        assert json.loads((output / "sensor_ranks_report.json").read_bytes()) == report
    original = (output / "run_plan.json").read_bytes()
    with pytest.raises(ValueError, match="new directory"):
        audit.audit(tmp_path / "data", output)
    assert (output / "run_plan.json").read_bytes() == original
