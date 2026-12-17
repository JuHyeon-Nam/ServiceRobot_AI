"""Synthetic retained-window examples; no physical failures or inference scores."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import audit_diagnosis_fit_runs as audit
from diagnosis_fit_runs import fit_run_layout, summarize_fit

T0 = "2026-01-01T00:00:00Z"
T1 = "2026-01-01T00:00:01Z"
T2 = "2026-01-01T00:00:02Z"
CLASSES = ["normal", "A", "B"]


def test_keep_intermediate_labels_and_cut_on_strict_gap_after_utc_sorting():
    times = [T0, "2026-01-01T09:01:00+09:00", "2025-12-31T19:02:00.000000001-05:00",
             "2026-01-01T00:02:01Z", "2026-01-01T00:02:02Z", "2026-01-01T00:02:03Z",
             "2026-01-01T00:02:04Z", T0, T1]
    order = [3, 8, 1, 5, 4, 7, 6, 0, 2]
    y = np.array([1, 1, 1, 0, 1, 2, 1, 1, 1])
    g = np.array(["r1"] * 7 + ["r2"] * 2)
    ts = np.asarray(times)
    result = summarize_fit(y, g, ts, CLASSES)
    assert summarize_fit(y[order], g[order], ts[order], CLASSES) == result
    assert result["by_robot"]["r1"]["by_class"]["A"]["length_counts"] == {"1": 3, "2": 1}
    assert result["by_class"]["A"] == {"rows": 7, "robots": 2, "runs": 5, "singletons": 3,
                                      "longest_rows": 2, "longest_share": 2 / 7,
                                      "top3_rows": 5, "top3_share": 5 / 7}
    assert result["by_robot"]["r2"]["top3_share"] == 1
    assert result["overall"]["runs"] == 7 and result["overall"]["rows"] == 9
    assert result["overall"]["top3_rows"] == 5


def test_runs_across_signed_epoch_and_extreme_gap_do_not_overflow():
    ts = ["1677-09-21T00:12:43.145224193Z", "2262-04-11T23:47:16.854775807Z",
          "1969-12-31T23:59:30Z", "1970-01-01T00:00:30Z"]
    _, starts, lengths = fit_run_layout([0] * 4, ["a", "a", "b", "b"], ts, 1)
    assert starts.tolist() == [0, 1, 2] and lengths.tolist() == [1, 1, 2]


def test_randomized_layout_is_a_lossless_permutation_matching_a_scalar_scan():
    rng = np.random.default_rng(317)
    n = 504
    groups = np.repeat(["x", "y", "z"], n // 3)
    y = rng.integers(0, 3, size=n)
    deltas = rng.choice([1, 60_000_000_000, 60_000_000_001, 75_000_000_000], size=n)
    ns = deltas.cumsum()
    ts = np.array([pd.Timestamp(int(t), tz="UTC").isoformat() for t in ns])
    permutation = rng.permutation(n)
    columns = [z[permutation] for z in (y, groups, ts)]
    before = [z.copy() for z in columns]
    order, starts, lengths = fit_run_layout(*columns, len(CLASSES))
    np.testing.assert_array_equal(permutation[order], np.arange(n))
    assert sum(lengths) == n and min(lengths) == 1
    expected = []
    for i in range(n):
        if not i or groups[i] != groups[i - 1] or y[i] != y[i - 1] or int(ns[i]) - int(ns[i - 1]) > 60 * 10**9:
            expected.append(i)
    assert starts.tolist() == expected
    assert lengths.tolist() == [b - a for a, b in zip(expected, expected[1:] + [n])]
    for original, column in zip(before, columns):
        np.testing.assert_array_equal(column, original)


@pytest.mark.parametrize("bad", ["", "not-a-time", "2026-01-01T00:00:01", "2026-02-30T00:00:00Z", "NaT",
                                 "2026-01-01T09:00:00+09:00", "2026-01-01T00:01:00.0000000001Z",
                                 "2262-04-11T23:47:16.854775808Z", "1500-01-01T00:00:00Z"])
def test_reject_invalid_or_duplicate_robot_times_even_when_labels_differ(bad):
    with pytest.raises(ValueError):
        fit_run_layout([0, 1], ["a", "a"], [T0, bad], 2)


@pytest.mark.parametrize("y,g,t", [([], [], []), ([0.5], ["a"], [T0]), ([False], ["a"], [T0]),
    ([-1], ["a"], [T0]), ([2], ["a"], [T0]), ([0], [" "], [T0]), ([0], [0], [T0]),
    ([0, 1], ["a", "b"], [T0]), ([0], ["a", "b"], [T0, T1]), ([[0]], ["a"], [T0]),
    ([0], ["a"], [[T0]]), ([0], ["a"], [None])])
def test_reject_malformed_descriptors(y, g, t):
    with pytest.raises(ValueError):
        fit_run_layout(y, g, t, 2)


def split(rows, robots, seed, names):
    y, g = rows["y"], rows["groups"]
    mask = np.isin(g, robots)
    table = {}
    for i, c in enumerate(names):
        counts = Counter(g[mask & (y == i)].tolist())
        table[c] = {"robots": len(counts), "rows": sum(counts.values()),
                    "per_robot": {r: {"rows": n} for r, n in counts.items()}}
    return {"split_seed": seed, "fit_assets": robots, "holdout_assets": sorted(set(g.tolist()) - set(robots)),
            "fit_rows": int(mask.sum()), "holdout_rows": int((~mask).sum()),
            "fit_index_sha256": audit.array_hash(np.flatnonzero(mask)),
            "holdout_index_sha256": audit.array_hash(np.flatnonzero(~mask)),
            "fit_labels_sha256": audit.array_hash(y[mask]), "fit_contributions": table}


def test_fixed_fit_ignores_all_held_labels_and_timestamps():
    rows = {"y": np.array([0, 1, 2, 1, 2]), "groups": np.array(list("abaab")),
            "target_times": np.array([T0, T0, T1, T2, T1])}
    source = split(rows, ["a"], 100, CLASSES)

    def run():
        fit, info = audit.verify_fit(rows, source, CLASSES)
        assert fit.tolist() == [0, 2, 3]
        return info, summarize_fit(rows["y"][fit], rows["groups"][fit], rows["target_times"][fit], CLASSES)

    expected = run()
    rows["y"][[1, 4]] = -1
    rows["target_times"][[1, 4]] = "invalid"
    assert run() == expected


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    data, parent = tmp_path / "data", tmp_path / "reference"
    data.mkdir()
    parent.mkdir()
    meta = json.loads((ROOT / "data/processed/enhanced_meta.json").read_bytes())
    meta.update(build_scope={"mode": "training_only", "official_validation_read": False,
                             "official_validation_windows_created": False},
                sequence_audit={"max_gap_seconds": 60, "duplicate_policy": "reject",
                                "timestamp_policy": "consistent_asset_clock; aware_times_normalized_to_utc"},
                window_contract={"history": "30 observations before target", "context": "at target time"})
    names = sorted(meta["err_map"], key=meta["err_map"].get)
    n = len(names)
    rows = {"y": np.tile(np.arange(n), 3), "groups": np.repeat(["a", "b", "c"], n),
            "target_times": np.tile([f"2026-01-01T00:00:{i:02d}Z" for i in range(n)], 3)}
    audit.write_json(data / "enhanced_meta.json", meta)
    np.savez_compressed(data / "enhanced_train.npz", **rows,
                        X=np.zeros((n * 3, 30, 7), "f4"), S=np.zeros((n * 3, 9), "f4"))
    reference = parent / "weight_report.json"
    paths = audit._inputs(data, reference)
    lineage = {k: audit.file_sha256(paths[k]) for k in ("training_windows", "dataset_metadata",
                                                        "serving_dataset_metadata", "serving_model_metadata")}
    plan = {"partitions": [], "data_kind": "synthetic_fixture", "lineage_sha256": lineage}
    completed = []
    for seed, robots in [(100, ["a", "b"]), (2026, ["a", "c"])]:
        part = split(rows, robots, seed, names)
        plan["partitions"].append(part)
        path = paths[f"reference_split_{seed}"]
        path.parent.mkdir()
        audit.write_json(path, {"split": part})
        completed.append({"split_seed": seed, "report_file": path.relative_to(parent).as_posix(),
                          "report_sha256": audit.file_sha256(path)})
    audit.write_json(paths["reference_plan"], plan)
    audit.write_json(reference, {"schema": "servicerobot.diagnosis.robot_weights_report.v1", "plan": plan,
        "input_hashes_unchanged": True, "completed_fits": 4, "completed_partitions": completed,
        "diagnostic_only": True, "operating_model_evaluated": False, "official_validation_evaluated": False,
        "automatic_promotion": False, "automatic_selection": False})
    monkeypatch.setattr(audit, "RECORDED_PARENT", audit.file_sha256(reference))
    return data, reference, tmp_path / "out"


@pytest.mark.parametrize("field", ["fit_index_sha256", "holdout_index_sha256", "fit_labels_sha256",
                                    "fit_assets", "fit_contributions", "per_robot"])
def test_reject_wrong_membership_or_recorded_counts(inputs, field):
    data, ref, _ = inputs
    rows, _, _ = audit.load_descriptors(data / "enhanced_train.npz")
    part = json.loads(ref.read_bytes())["plan"]["partitions"][0]
    table = part["fit_contributions"]
    if field == "fit_assets":
        part[field].append("c")
    elif field == "fit_contributions":
        table.pop("정상")
    elif field == "per_robot":
        table["정상"]["per_robot"]["a"]["rows"] += 1
    else:
        part[field] = "0" * 64
    with pytest.raises(ValueError):
        audit.verify_fit(rows, part, list(table) if field != "fit_contributions" else [*table, "정상"])


@pytest.mark.parametrize("key", ["training_windows", "dataset_metadata", "reference_report",
                                  "reference_plan", "reference_split_2026"])
def test_reject_changed_inputs_before_writing(inputs, key):
    data, ref, out = inputs
    file = audit._inputs(data, ref)[key]
    file.write_bytes(file.read_bytes() + b" " if key != "reference_plan" else b"{}")
    with pytest.raises(ValueError):
        audit.audit(data, ref, out)
    assert not out.exists()


def test_end_to_end_no_overwrite_and_no_payload_or_holdout_export(inputs):
    data, ref, out = inputs
    for dest in (data / "new", ref.parent / "new", ROOT / "data/processed/new"):
        with pytest.raises(ValueError, match="separate"):
            audit.audit(data, ref, dest)
    alias = out.parent / "alias"
    alias.symlink_to(data, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        audit.audit(data, ref, alias / "new")
    report = audit.audit(*inputs)
    assert report == json.loads((out / "fit_runs_report.json").read_bytes())
    assert not any(report[k] for k in ("sensor_payloads_loaded", "official_validation_read", "model_trained"))
    for part in report["completed_partitions"]:
        path = out / part["report_file"]
        assert audit.file_sha256(path) == part["report_sha256"]
        assert part["runs"] == part["fit_rows"] == 18
        assert "target_times" not in path.read_text()
    with pytest.raises(ValueError, match="new directory"):
        audit.audit(*inputs)


def test_failure_preserves_partial_results(inputs, monkeypatch):
    data, ref, out = inputs
    original = audit.summarize_fit

    def fail_second(*args):
        if (out / "split-100.json").exists():
            raise ValueError("fixture interruption")
        return original(*args)

    monkeypatch.setattr(audit, "summarize_fit", fail_second)
    with pytest.raises(ValueError, match="interruption"):
        audit.audit(data, ref, out)
    assert (out / "run_plan.json").is_file() and (out / "split-100.json").is_file()
    assert not (out / "fit_runs_report.json").exists()
    assert json.loads((out / "training_events.jsonl").read_text().splitlines()[-1])["event"] == "audit_failed"
