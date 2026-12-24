"""Synthetic checks of boundaries, categorical transitions and evidence guards."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import audit_holdout_runs as audit
from audit_run_weight_pairs import paired_counts
from benchmark_centered import array_hash
from diagnosis_equal_runs import CONTROL, CANDIDATE, MODES
from diagnosis_holdout_runs import check_totals, summarize

NAMES = ["A", "정상", "B"]


def example():
    # Same robot: a 60-second gap stays in a run. An intervening normal,
    # a different fault and a 61-second gap are all separate boundaries.
    y = np.array([0, 0, 1, 0, 2, 2, 2, 1, 1, 0, 0])
    times = ["00:00", "01:00", "01:01", "01:02", "01:03", "01:04", "02:05", "02:06", "02:07", "00:00", "00:01"]
    groups = np.array(list("aaaaaaaaabb"))
    times = np.array(["2026-01-01T00:" + t + "Z" for t in times])
    b = np.array([1, 1, 0, 2, 1, 2, 1, 1, 1, 0, 0])
    c = np.array([1, 2, 1, 0, 1, 1, 1, 1, 2, 1, 0])
    return y, groups, times, {CONTROL: b, CANDIDATE: c}


def evidence(y, groups, preds):
    b, c = (preds[m] for m in MODES)
    full = {"normal_rows": 3, "fault_rows": 8}
    for m, p in preds.items():
        full[m] = dict(normal_false_alarm_rows=int(((y == 1) & (p != 1)).sum()),
                       fault_miss_rows=int(((y != 1) & (p == 1)).sum()),
                       correct_fault_type_rows=int(((y != 1) & (p == y)).sum()),
                       wrong_fault_type_rows=int(((y != 1) & (p != y) & (p != 1)).sum()))
    return {"by_robot": {k: paired_counts(y[groups == k], b[groups == k], c[groups == k], 3)
                         for k in np.unique(groups)}, "sensitivity": {"full": full}}


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_shuffled_run_transitions_and_partial_misses(seed):
    y, g, t, predictions = example()
    ids = np.random.default_rng(seed).permutation(len(y))
    result = summarize(y[ids], g[ids], t[ids], {k: p[ids] for k, p in predictions.items()}, NAMES)
    check_totals(result, evidence(y, g, predictions), NAMES)
    f, n = result["overall"]["fault"], result["overall"]["normal"]
    assert f["runs"] == 5 and f["windows"] == 8
    assert f["transitions"] == [[1, 1, 0], [0, 0, 1], [1, 0, 1]]
    assert n["transitions"] == [[0, 1], [1, 0]]
    assert f[CONTROL]["miss_windows_in_all_missed_runs"] == 3
    assert f[CONTROL]["miss_windows"] == 4
    assert f[CANDIDATE]["top3_miss_share"] == 4 / 5
    assert result["by_robot"]["b"]["normal"][CONTROL]["alarmed_run_rate"] is None
    assert result["by_robot"]["b"]["fault"][CONTROL]["top3_miss_share"] is None
    assert result["by_length"]["1"]["fault"]["runs"] == 2
    assert result["by_length"]["101+"]["fault"][CONTROL]["typed_run_rate"] is None


def test_band_boundaries_and_concentration():
    lengths = [1, 2, 10, 11, 30, 31, 100, 101]
    groups = np.repeat(np.array(list("abcdefgh")), lengths)
    times = np.concatenate([np.arange(n) for n in lengths])
    t = np.array([f"2026-01-01T00:{s//60:02}:{s%60:02}Z" for s in times])
    y = np.zeros(len(t), dtype=int)
    result = summarize(y, groups, t, {CONTROL: y + 1, CANDIDATE: y + 2}, NAMES)
    assert [v["fault"]["runs"] for v in result["by_length"].values()] == [1, 2, 2, 2, 1]
    f = result["overall"]["fault"]
    assert f[CONTROL]["top3_miss_windows"] == 232
    assert f[CONTROL]["top3_miss_share"] == 232 / sum(lengths)
    assert f[CANDIDATE]["wrong_only_runs"] == len(lengths)


@pytest.mark.parametrize("case", ["float", "range", "length", "arms", "time", "class"])
def test_reject_bad_alignment(case):
    y, g, t, p = example()
    names = NAMES.copy()
    if case == "float":
        p[CONTROL] = p[CONTROL].astype(float)
    elif case == "range":
        p[CANDIDATE][0] = 3
    elif case == "length":
        p[CONTROL] = p[CONTROL][1:]
    elif case == "arms":
        del p[CONTROL]
    elif case == "time":
        t[0] = t[1]
    else:
        names[1] = "missing"
    with pytest.raises(ValueError):
        summarize(y, g, t, p, names)


@pytest.mark.parametrize("case", ["alarm", "miss", "wrong", "correct", "support", "total", "roster"])
def test_ignoring_window_drift_is_not_allowed(case):
    y, g, t, p = example()
    result = summarize(y, g, t, p, NAMES)
    pair = evidence(y, g, p)
    cells = result["by_robot"]["a"]["by_class"]
    if case == "alarm":
        cells["정상"][CONTROL]["false_alarm_windows"] += 1
    elif case == "support":
        cells["B"]["windows"] += 1
    elif case == "total":
        result["overall"]["fault"][CONTROL]["miss_windows"] += 1
    elif case == "roster":
        del pair["by_robot"]["a"]
    else:
        cells["A"][CANDIDATE][{"miss": "miss_windows", "wrong": "wrong_type_windows",
                               "correct": "correct_type_windows"}[case]] += 1
    with pytest.raises(ValueError):
        check_totals(result, pair, NAMES)


@pytest.mark.parametrize("key", ["holdout_index_sha256", "holdout_labels_sha256", "fit_index_sha256", "fit_assets"])
def test_holdout_membership_guard(key):
    y, g, _, _ = example()
    part = {"holdout_assets": ["a"], "fit_assets": ["b"], "holdout_rows": 9,
            "holdout_index_sha256": array_hash(np.arange(9)), "holdout_labels_sha256": array_hash(y[:9]),
            "fit_index_sha256": array_hash(np.arange(9, 11))}
    rows = {"y": y, "groups": g}
    np.testing.assert_array_equal(audit.holdout(rows, part), np.arange(9))
    part[key] = ["a", "b"] if key == "fit_assets" else "changed"
    with pytest.raises(ValueError):
        audit.holdout(rows, part)


@pytest.mark.parametrize("case", ["verified", "changed_plan", "wrong_counts"])
def test_audit_writes_only_aggregates_and_preserves_partial_evidence(tmp_path, monkeypatch, case):
    y, g, t, p = example()
    pair = evidence(y, g, p)
    if case == "wrong_counts":
        pair["sensitivity"]["full"]["fault_rows"] += 1
    data = {"y": y, "groups": g, "target_times": t}
    path = tmp_path / "tiny.npz"
    np.savez(path, y=y)
    paths = {"training_windows": path}
    plan = dict(class_order=NAMES, feature_policy={}, lineage_sha256=audit._hashes(paths),
                partitions=[{"split_seed": 100, "holdout_rows": len(y)}])
    output = tmp_path / "output"
    monkeypatch.setattr(audit, "_prepare", lambda *_: (plan, paths, data, {100: np.arange(len(y))}, {100: ({}, pair)}))
    monkeypatch.setattr(audit, "load_dataset", lambda *_, **kw: data)

    def predict(*_):
        saved = output / "run_plan.json"
        assert json.loads(saved.read_bytes()) == plan
        if case == "changed_plan":
            saved.write_bytes(b"{}")
        return p
    monkeypatch.setattr(audit, "_predict", predict)
    args = (tmp_path / "data", tmp_path / "models", output)
    if case == "verified":
        report = audit.audit(*args)
        assert report["completed_partitions"][0]["fault_runs"] == 5
        assert "2026-01-01" not in (output / "split-100.json").read_text()
    else:
        with pytest.raises(ValueError):
            audit.audit(*args)
        assert not (output / "holdout_runs_report.json").exists()
        assert "audit_failed" in (output / "training_events.jsonl").read_text()
    with pytest.raises(ValueError, match="new directory"):
        audit.audit(*args)
