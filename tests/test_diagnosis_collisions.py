"""Synthetic exact-conflict checks; no trained-model performance claims."""
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import audit_diagnosis_collisions as runner
import diagnosis_collisions as conflicts
from diagnosis_evaluation import asset_holdout
from train_diagnosis import file_sha256

NAMES = ["E-INF-E", "정상"]
SERVING = ROOT / "data/processed"


def batch(features, labels=None, assets=None, indices=None):
    n = len(features)
    return (features, np.array(labels if labels is not None else [0] * n),
            np.array(assets if assets is not None else [0] * n),
            np.array(indices if indices is not None else range(n)))


def test_exact_conflicts_are_counted_across_batches_and_robots(tmp_path):
    matrix = np.zeros((5, 249), dtype="f4")
    matrix[3:, 0] = 1
    original = matrix.copy()
    data = [batch(matrix[:2], [0, 1], [0, 0], [0, 1]), batch(matrix[2:], [1, 0, 0], [1, 1, 1], [2, 3, 4])]
    report = conflicts.audit_batches(iter(data), NAMES, ["a", "b"], tmp_path / "audit.sqlite")
    assert report["rows"] == 5 and report["exact_input_patterns"] == 2
    assert report["repeated_rows_beyond_first"] == 3 and report["duplicated_patterns"] == 2
    assert report["conflicting_patterns"] == 1 and report["rows_in_conflicting_patterns"] == 3
    assert report["class_rows_in_conflicting_patterns"] == {"E-INF-E": 1, "정상": 2}
    assert report["within_robot_conflicting_patterns"] == report["across_robot_conflicting_patterns"] == 1
    assert report["focus_normal"]["rows"] == 3
    assert report["focus_normal"]["within_robot_patterns"] == report["focus_normal"]["across_robot_patterns"] == 1
    observations = report["focus_normal"]["examples"][0]["observations"]
    assert [r["first_dataset_row"] for r in observations] == [0, 1, 2]
    np.testing.assert_array_equal(matrix, original)


def test_forced_digest_collisions_do_not_merge_different_feature_payloads(tmp_path, monkeypatch):
    monkeypatch.setattr(conflicts, "fingerprint", lambda value: b"x" * 32)
    matrix = np.zeros((3, 249), dtype="f4")
    matrix[1, 0] = 1
    report = conflicts.audit_batches([batch(matrix, [0, 1, 1])], NAMES, ["a"], tmp_path / "collision.sqlite")
    assert report["exact_input_patterns"] == 2 and report["digest_collision_patterns_separated"] == 1
    assert report["rows_in_conflicting_patterns"] == 2
    assert report["focus_normal"]["class_rows"] == {"E-INF-E": 1, "정상": 1}


def test_signed_zero_endianness_and_adjacent_float32_values(tmp_path):
    matrix = np.zeros((3, 249), dtype=">f4")
    matrix[1] = -0.0
    matrix[2, 0] = np.nextafter(np.float32(0), np.float32(1))
    before = matrix.tobytes()
    report = conflicts.audit_batches([batch(matrix, [0, 1, 0])], NAMES, ["a"], tmp_path / "numeric.sqlite")
    assert report["exact_input_patterns"] == 2 and report["rows_in_conflicting_patterns"] == 2
    assert matrix.tobytes() == before


@pytest.mark.parametrize("kind", ["nan", "dtype", "shape", "label", "asset", "index", "empty", "batch_budget"])
def test_bad_batches_do_not_return_a_success_report(tmp_path, kind):
    data = batch(np.zeros((2, 249), dtype="f4"))
    features, labels, assets, indices = data
    if kind == "nan":
        features[0, 0] = np.nan
    elif kind == "dtype":
        features = features.astype("f8")
    elif kind == "shape":
        features = features[:, :248]
    elif kind == "label":
        labels[0] = 2
    elif kind == "asset":
        assets[0] = -1
    elif kind == "index":
        indices[:] = 0
    elif kind == "empty":
        features, labels, assets, indices = features[:0], labels[:0], assets[:0], indices[:0]
    with pytest.raises(ValueError):
        conflicts.audit_batches([(features, labels, assets, indices)], NAMES, ["a"], tmp_path / "bad.sqlite",
                                batch_rows=1 if kind == "batch_budget" else 4096)


def test_repeated_source_index_across_batches_is_rejected(tmp_path):
    data = batch(np.zeros((1, 249), dtype="f4"))
    with pytest.raises(ValueError, match="strictly increasing"):
        conflicts.audit_batches([data, data], NAMES, ["a"], tmp_path / "repeat.sqlite")


def test_database_budget_and_existing_file_preservation(tmp_path):
    matrix = np.zeros((200, 249), dtype="f4")
    matrix[:, 0] = np.arange(200)
    path = tmp_path / "limited.sqlite"
    with pytest.raises(sqlite3.OperationalError, match="full"):
        conflicts.audit_batches([batch(matrix)], NAMES, ["a"], path, database_bytes=65536)
    assert path.stat().st_size <= 65536
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        conflicts.audit_batches([batch(matrix)], NAMES, ["a"], path)
    assert path.read_bytes() == before


def test_hash_flood_budget_preserves_content_distinction(tmp_path, monkeypatch):
    monkeypatch.setattr(conflicts, "fingerprint", lambda value: b"x" * 32)
    matrix = np.zeros((2, 249), dtype="f4")
    matrix[1, 0] = 1
    with pytest.raises(ValueError, match="verification budget"):
        conflicts.audit_batches([batch(matrix)], NAMES, ["a"], tmp_path / "flood.sqlite", bucket_limit=1)


@pytest.mark.parametrize("kwargs", [{"cache_mib": True}, {"database_bytes": 65537}, {"batch_rows": 4097},
                                   {"bucket_limit": 0}, {"examples": 21}])
def test_invalid_limits_precede_database_creation(tmp_path, kwargs):
    path = tmp_path / "bad-limit.sqlite"
    with pytest.raises(ValueError):
        conflicts.audit_batches([], NAMES, ["a"], path, **kwargs)
    assert not path.exists()


@pytest.fixture
def prepared(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    meta = json.loads((SERVING / "enhanced_meta.json").read_text())
    (data / "enhanced_meta.json").write_text(json.dumps(meta))
    y = np.tile(np.arange(9), 6)
    groups = np.repeat([f"robot-{i}" for i in range(6)], 9)
    contexts = np.zeros((len(y), 9), dtype="f4")
    contexts[:, 3] = np.repeat(np.arange(6), 9)
    np.savez_compressed(data / "enhanced_train.npz", X=np.zeros((len(y), 30, 7), dtype="f4"), S=contexts, y=y, groups=groups)
    reference = tmp_path / "reference.json"
    parts = []
    for seed in (100, 2026):
        fit, held = asset_holdout(y, groups, seed, require_all_classes=True)
        parts.append({"split_seed": seed, "fit_assets": sorted(set(groups[fit])), "holdout_assets": sorted(set(groups[held]))})
    reference.write_text(json.dumps({"schema": "servicerobot.diagnosis.ablation_report.v1", "diagnostic_only": True,
        "plan": {"lineage_sha256": {"training_windows": file_sha256(data / "enhanced_train.npz"),
                                   "dataset_metadata": file_sha256(data / "enhanced_meta.json")}, "partitions": parts}}))
    return data, reference


def test_real_audit_uses_only_fit_features_and_preserves_inputs(prepared, tmp_path, monkeypatch):
    data, reference = prepared
    output = tmp_path / "audit"
    original = runner.audit_batches
    calls = []

    def checked(batches, names, assets, database, **kwargs):
        plan = json.loads((output / "run_plan.json").read_text())
        seed = int(database.name.split("-")[1])
        part = next(p for p in plan["partitions"] if p["split_seed"] == seed)

        def rows():
            for matrix, labels, robots, indices in batches:
                assert all(assets[int(r)] in part["fit_assets"] for r in robots)
                assert matrix.shape[0] <= 7
                yield matrix, labels, robots, indices

        report = original(rows(), names, assets, database, **kwargs)
        assert report["rows"] == part["fit_rows"]
        calls.append(database.name)
        return report

    monkeypatch.setattr(runner, "audit_batches", checked)
    import lightgbm
    monkeypatch.setattr(lightgbm.LGBMClassifier, "fit", lambda *a, **kw: pytest.fail("unexpected training"))
    protected = {p: file_sha256(p) for p in (*data.iterdir(), SERVING / "robot_pdm_enhanced.txt")}
    report = runner.audit(data, output, SERVING, reference, batch_rows=7, database_mib=1, data_kind="synthetic_fixture")
    assert len(calls) == len(report["results"]) == 4
    assert not report["model_trained"] and not report["model_performance_evaluated"]
    assert not report["official_validation_read"] and not report["operating_model_read"]
    assert report["plan"]["holdout_feature_rows_audited"] == 0
    assert report["input_hashes_unchanged"]
    assert protected == {p: file_sha256(p) for p in protected}
    assert report == json.loads((output / "conflict_audit.json").read_text())
    with np.load(data / "enhanced_train.npz") as raw:
        for item in report["results"]:
            view = json.loads((output / item["report_file"]).read_text())
            assert file_sha256(output / view["database_file"]) == view["database_sha256"]
            for example in view["focus_normal"]["examples"]:
                for observation in example["observations"]:
                    i = observation["first_dataset_row"]
                    assert raw["groups"][i] == observation["asset"]
                    assert report["plan"]["feature_names"] and raw["y"][i] == names_index(observation["class_name"])


def names_index(name):
    return json.loads((SERVING / "enhanced_meta.json").read_text())["err_map"][name]


@pytest.mark.parametrize("kwargs", [{"batch_rows": True}, {"batch_rows": 4097}, {"database_mib": 0}, {"data_kind": "fake"}])
def test_runner_bad_config_before_reads(tmp_path, monkeypatch, kwargs):
    monkeypatch.setattr(runner, "file_sha256", lambda *a: pytest.fail("unexpected input read"))
    with pytest.raises(ValueError):
        runner.audit(tmp_path / "data", tmp_path / "out", SERVING, tmp_path / "ref", **kwargs)


@pytest.mark.parametrize("kind", ["memory", "disk", "reference"])
def test_runner_guards_before_loading_or_output(prepared, tmp_path, monkeypatch, kind):
    data, reference = prepared
    if kind == "memory":
        monkeypatch.setattr(runner, "inspect_dataset", lambda *a: {"estimates": {"required_array_payload_bytes": 2**40}})
    elif kind == "disk":
        from collections import namedtuple
        monkeypatch.setattr(runner.shutil, "disk_usage", lambda *a: namedtuple("Usage", "free")(0))
    else:
        reference.write_text("{}")
    monkeypatch.setattr(runner, "load_dataset", lambda *a, **kw: pytest.fail("unexpected sensor read"))
    output = tmp_path / "blocked"
    with pytest.raises(ValueError):
        runner.audit(data, output, SERVING, reference, database_mib=1)
    assert not output.exists()


def test_failure_or_input_change_preserves_partial_work_not_completion(prepared, tmp_path, monkeypatch):
    data, reference = prepared
    original = runner.audit_batches

    def changed(*a, **kw):
        report = original(*a, **kw)
        reference.write_text(reference.read_text() + " ")
        return report

    monkeypatch.setattr(runner, "audit_batches", changed)
    output = tmp_path / "changed"
    with pytest.raises(ValueError, match="inputs changed"):
        runner.audit(data, output, SERVING, reference, database_mib=1)
    assert (output / "run_plan.json").exists() and not (output / "conflict_audit.json").exists()
    assert json.loads((output / "training_events.jsonl").read_text().splitlines()[-1])["event"] == "conflict_audit_failed"
    with pytest.raises(ValueError, match="new directory"):
        runner.audit(data, output, SERVING, reference, database_mib=1)
