"""Synthetic direct-pair oracle and fail-closed checks for the run rank audit."""
from fractions import Fraction
from itertools import product
import json
from math import lcm
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import audit_run_ranks as audit
from benchmark_centered import array_hash
from diagnosis_fit_runs import summarize_fit
import diagnosis_run_ranks as ranks
from diagnosis_sensor_ranks import FAULT, NORMAL, compare_column, compare_robot


def compare(f, n, fs, ns):
    f, n = np.asarray(f, "f4"), np.asarray(n, "f4")
    return ranks.compare_runs(f, n, fs, ns, compare_column(f, n))


@pytest.mark.parametrize("seed", range(6))
def test_exact_against_cartesian_fractions(seed):
    rng = np.random.default_rng(seed)
    fs, ns = (rng.integers(1, 8, size=k).tolist() for k in (4, 6))
    f, n = (rng.integers(-3, 4, size=sum(sizes)).tolist() for sizes in (fs, ns))
    totals = dict.fromkeys(("greater", "equal", "less"), Fraction())
    def windows(values, sizes):
        return list(zip(values, [s for s in sizes for _ in range(s)], strict=True))
    for (x, a), (y, b) in product(windows(f, fs), windows(n, ns)):
        totals["greater" if x > y else "less" if x < y else "equal"] += Fraction(1, a * b)
    result = compare(f, n, fs, ns)["run"]
    assert result["pairs"] == len(fs) * len(ns)
    for key, value in totals.items():
        assert Fraction(int(result[key]), int(result["units_per_pair"])) == value
    assert result["signed_effect"] == float((totals["greater"] - totals["less"]) / result["pairs"])
    assert result["tie_rate"] == float(totals["equal"] / result["pairs"])


def test_reversal_and_zero_on_either_side():
    f = [2] * 5 + [0, 0]
    row = compare(f, [1], [5, 1, 1], [1])
    assert row["window"]["signed_effect"] == 3 / 7
    assert row["run"]["signed_effect"] == -1 / 3 and row["reversed"]
    reverse = compare([1], f, [1], [5, 1, 1])
    assert reverse["run"]["signed_effect"] == 1 / 3 and reverse["reversed"]
    for fs, zero in (([5, 2], "run"), ([2, 2, 4], "window")):
        result = compare([2] * sum(fs[:-1]) + [0] * fs[-1], [1], fs, [1])
        assert result[zero]["direction"] == 0 and not result["reversed"]


def test_exact_ties_and_large_integer_scale():
    sizes = [37, 41, 43, 47, 53, 59, 61]
    x = [-0.0] * sum(sizes)
    result = compare(x, x, sizes, sizes)["run"]
    assert int(result["units_per_pair"]) == lcm(*sizes) ** 2 > 2 ** 63
    assert result["tie_rate"] == 1 and result["direction"] == 0
    one_up = np.nextafter(np.float32(1), np.float32(2))
    assert compare([one_up], [1], [1], [1])["run"]["direction"] == 1


@pytest.mark.parametrize("sizes", [[], [2], [0, 1], [-1, 2], [True], [1.0]])
def test_bad_run_alignment(sizes):
    with pytest.raises(ValueError, match="run lengths"):
        compare([0], [0], sizes, [1])


@pytest.mark.parametrize("values", [np.ones(1), np.ones((1, 1), "f4"), np.array([np.inf], "f4")])
def test_invalid_values(values):
    with pytest.raises(ValueError, match="float32"):
        ranks.compare_runs(values, np.ones(1, "f4"), [1], [1], {})


def test_reject_changed_window_and_weighted_results():
    x = np.ones(1, "f4")
    with pytest.raises(ValueError, match="window counts"):
        ranks.compare_runs(x, x, [1], [1], {**compare_column(x, x), "equal": 0})
    with pytest.raises(ValueError, match="per-run"):
        ranks._check_by_run(x, x, [1], [1], (1, 0, 0), 1)


def example():
    # Shuffled: a's first two fault rows are 60 s apart. The third label breaks
    # the run, as does a gap of 61 s. Robot b must not contribute any rows.
    y = np.array([0, 1, 0, 2, 0, 0, 1, 0])
    groups = np.array(list("aaaaaaab"))
    times = np.array(["2026-01-01T00:" + t + "Z" for t in
                      ["01:02", "02:04", "00:00", "01:01", "01:00", "02:03", "02:05", "00:00"]])
    rng = np.random.default_rng(2)
    return dict(y=y, groups=groups, target_times=times, X=rng.normal(size=(8, 30, 7)).astype("f4"),
                S=rng.normal(size=(8, 9)).astype("f4"))


NAMES = [FAULT, NORMAL, "other"]


def test_layout_before_filtering_and_third_label_drift():
    data = example()
    args = (data["y"], data["groups"], data["target_times"], NAMES)
    expected = summarize_fit(*args)["by_robot"]
    order, cells = ranks.checked_layout(*args, expected)
    assert order.tolist() == [2, 4, 3, 0, 5, 1, 6, 7]
    assert cells["a", FAULT] == [2, 1, 1] and cells["b", FAULT] == [1]
    expected["a"]["by_class"]["other"]["length_counts"] = {"2": 1}
    with pytest.raises(ValueError, match="histograms"):
        ranks.checked_layout(*args, expected)


@pytest.mark.parametrize("failure", [None, "base", "order", "lineage"])
def test_saved_plan_precedes_comparison_and_failure_has_no_report(tmp_path, monkeypatch, failure):
    data = example()
    ids = np.arange(7)
    path = tmp_path / "train.npz"
    np.savez(path, **data)
    paths = {"training_windows": path}
    hashes = audit._hashes(paths)
    cell = summarize_fit(data["y"][ids], data["groups"][ids], data["target_times"][ids], NAMES)
    order, cells = ranks.checked_layout(data["y"][ids], data["groups"][ids], data["target_times"][ids],
                                       NAMES, cell["by_robot"])
    base = compare_robot(data, ids, NAMES)
    prior = dict(class_order=NAMES, columns=ranks.COLUMNS, normal=NORMAL, fault=FAULT, ties="exact_float32")
    monkeypatch.setattr(audit, "_inputs", lambda _: (paths, hashes, {}, prior))
    if failure == "base":
        base["columns"]["mean.speed"]["pairs"] += 1
    part = dict(split_seed=100, ordered_index_sha256=array_hash(order), robots={"a": {"robot_index_sha256": array_hash(ids)}})
    if failure == "order":
        order = order[::-1]
    inputs = {100: (order, cells, {"a": base})}
    monkeypatch.setattr(audit, "_prepare", lambda *_: ([part], inputs, (data["y"], data["groups"])))
    folder = tmp_path / "result"
    plan = folder / "run_plan.json"
    report = folder / "run_ranks_report.json"
    original = audit._partition

    def checked(*args):
        assert plan.is_file() and not report.exists()
        if failure == "lineage":
            monkeypatch.setattr(audit, "_hashes", lambda _: {})
        return original(*args)
    monkeypatch.setattr(audit, "_partition", checked)
    if failure:
        with pytest.raises(ValueError, match="window counts|time-ordered|inputs or plan"):
            audit.audit(tmp_path / "data", folder)
        assert not report.exists()
        assert "audit_failed" in (folder / "training_events.jsonl").read_text()
    else:
        result = audit.audit(tmp_path / "data", folder)
        assert json.loads(report.read_bytes()) == result
        assert result["completed_partitions"][0]["checked_columns"] == 15
        robot = json.loads((folder / "split-100.json").read_bytes())["by_robot"]["a"]
        assert robot["fault_runs"] == 3 and robot["normal_runs"] == 1
        assert robot["fault_rows"] == 4 and robot["normal_rows"] == 2
    with pytest.raises(ValueError, match="new directory"):
        audit.audit(tmp_path / "data", folder)
