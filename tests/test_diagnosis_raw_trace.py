"""Synthetic raw trace reconstruction and scope guards, not field-performance tests."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import zipfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import diagnosis_raw_trace as raw
import trace_diagnosis_raw as runner
from build_enhanced_dataset import DYN, STAT_NUM, parse_record
from diagnosis_collisions import canonical_features
from diagnosis_temporal import _utc_ns
from pdm_runtime import make_feature_matrix
from train_diagnosis import file_sha256

SERVING = ROOT / "data/processed"


@pytest.fixture
def prepared(tmp_path):
    base, data, evidence = [tmp_path / name for name in ("raw", "data", "evidence")]
    folder = base / "Training/02.라벨링데이터"
    folder.mkdir(parents=True)
    data.mkdir()
    evidence.mkdir()
    metadata = json.loads((SERVING / "enhanced_meta.json").read_text())
    metadata.update({"window_contract": {"history": "30 observations before target", "context": "at target time"},
        "sequence_audit": {"max_gap_seconds": 60, "duplicate_policy": "reject",
                           "timestamp_policy": "consistent_asset_clock; aware_times_normalized_to_utc"},
        "build_scope": {"mode": "training_only"},
        "history_policy": {"mode": "experimental_unassigned_dynamic_history_only"}})
    targets = [31, 71, 111, 151, 191, 231]
    labels = ["E-INF-A", "E-INF-E", "E-ENV-O", "E-RBT-E", "E-ENV-O", "정상"]
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    documents = []
    for i in range(232):
        documents.append({"deviceId": "robot-a", "deviceType": "배송로봇",
            "createdAt": (start + timedelta(seconds=i)).isoformat(), "siteData": {"crowd": "LOW"},
            "deviceData": {"batteryLevel": 49 if i in targets[::2] else 50, "collision": 0, "obstacle": 0,
                "isOffline": 0, "nowCharging": 0, "emergencyStop": 0,
                "mainState": "UNKNOWN" if i == 30 else "DELIVERY",
                "standardLocationData": {"speed": 1, "x": 0, "y": 0, "degree": 0},
                "totalOperationData": {"batteryUse": i // 80 + 1, "batteryCycleCount": 0, "distance": 10}},
            "errorData": {"errorCode": labels[targets.index(i)] if i in targets else
                          "NOT_ASSIGNED" if i == 30 else "정상", "note": "not an input feature"}})
    archive = folder / "synthetic.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        for i in reversed(range(len(documents))):
            stream.writestr(f"{i}.json", json.dumps(documents[i]))
    metadata["history_policy"]["training_archives"] = [
        {"archive": archive.name, "bytes": archive.stat().st_size, "sha256": file_sha256(archive)}]
    (data / "enhanced_meta.json").write_text(json.dumps(metadata))
    records = [parse_record(d) for d in documents]
    X, S, y, times = [], [], [], []
    for i in targets:
        X.append([[record[k] for k in DYN] for record in records[i-30:i]])
        record = records[i]
        S.append([record[k] for k in STAT_NUM] + [metadata["devtype_map"][record["deviceType"]],
                                                metadata["mainstate_map"][record["mainState"]]])
        y.append(metadata["err_map"][record["errorCode"]])
        times.append(record["createdAt"])
    X, S = np.array(X, dtype="f4"), np.array(S, dtype="f4")
    np.savez_compressed(data / "enhanced_train.npz", X=X, S=S, y=np.array(y),
                        groups=np.array(["robot-a"] * 6), target_times=np.array(times))
    database = evidence / "patterns.sqlite"
    examples = []
    with sqlite3.connect(database) as con:
        con.executescript("CREATE TABLE patterns(id INTEGER PRIMARY KEY,payload BLOB,digest BLOB);"
                          "CREATE TABLE counts(pattern,label,asset,n,first_row);")
        for p in range(3):
            payload = canonical_features(make_feature_matrix(X[[2*p]], S[[2*p]]))[0].tobytes()
            assert canonical_features(make_feature_matrix(X[[2*p+1]], S[[2*p+1]]))[0].tobytes() == payload
            digest = hashlib.sha256(payload).digest()
            con.execute("INSERT INTO patterns VALUES(?,?,?)", (p+1, payload, digest))
            obs = []
            for index in (2*p, 2*p+1):
                con.execute("INSERT INTO counts VALUES(?,?,?,?,?)", (p+1, y[index], 0, 1, index))
                obs.append({"first_dataset_row": index, "asset": "robot-a", "class_name": labels[index]})
            examples.append({"pattern_id": p+1, "fingerprint_hex": digest.hex(), "observations": obs})
    view = {"schema": "servicerobot.diagnosis.feature_conflicts.v1", "split_seed": 100, "feature_policy": "full",
            "database_sha256": file_sha256(database), "other_conflict_examples": examples}
    view_path = evidence / "split-100-full.json"
    view_path.write_text(json.dumps(view))
    reference = evidence / "conflict_audit.json"
    reference.write_text(json.dumps({"schema": "servicerobot.diagnosis.conflict_audit.v1",
        "plan": {"lineage_sha256": {"training_windows": file_sha256(data / "enhanced_train.npz"),
                                   "dataset_metadata": file_sha256(data / "enhanced_meta.json")},
                 "partitions": [{"split_seed": 100, "fit_assets": ["robot-a"]}]},
        "results": [{"split_seed": 100, "feature_policy": "full", "report_sha256": file_sha256(view_path)}]}))
    cases = [{"asset": "robot-a", "target_ns": _utc_ns(t)} for t in times]
    return base, data, reference, database, metadata, archive, cases, documents


def test_unsorted_zip_history_includes_unassigned_but_not_target(prepared):
    _, data, _, _, metadata, archive, cases, _ = prepared
    windows, counts = raw.collect_windows([archive], cases, metadata)
    assert counts["json_records_scanned"] == 232 and counts["retained_case_points"] == 186
    with np.load(data / "enhanced_train.npz") as expected:
        for i, window in enumerate(windows):
            X, S, y, current = raw.reconstruct(window, metadata)
            np.testing.assert_array_equal(X, expected["X"][i])
            np.testing.assert_array_equal(S, expected["S"][i])
            assert y == expected["y"][i]
            summary = raw.window_summary(window, X, current)
            assert summary["target_gap_seconds"] == 1 and summary["history_span_seconds"] == 30
            assert not summary["target_observation_in_history"]
            assert summary["changed_model_sensor_fields"] == (["batteryLevel"] if i % 2 == 0 else [])
        assert raw.window_summary(windows[0], expected["X"][0], raw.reconstruct(windows[0], metadata)[3])["history_unassigned_records"] == 1


@pytest.mark.parametrize("kind", ["missing_target", "missing_history", "duplicate", "bad_dynamic", "gap"])
def test_raw_reconstruction_rejects_incomplete_or_ambiguous_source(prepared, tmp_path, kind):
    _, _, _, _, meta, _, cases, docs = prepared
    docs = docs[:32]
    if kind == "missing_target":
        docs = docs[:-1]
    elif kind == "missing_history":
        docs = docs[2:]
    elif kind == "duplicate":
        docs.append(docs[5])
    elif kind == "bad_dynamic":
        docs[5]["deviceData"].pop("batteryLevel")
    else:
        meta["sequence_audit"]["max_gap_seconds"] = .5
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as stream:
        for i, doc in enumerate(docs):
            stream.writestr(f"{i}.json", json.dumps(doc))
    with pytest.raises(ValueError):
        raw.collect_windows([path], cases[:1], meta)


@pytest.mark.parametrize("name,value", [("MAX_JSON_BYTES", 10), ("MAX_JSON_RECORDS", 3),
                                       ("MAX_MEMBERS_PER_ARCHIVE", 2), ("MAX_CANDIDATES_PER_CASE", 2)])
def test_raw_scan_budgets(prepared, monkeypatch, name, value):
    _, _, _, _, metadata, archive, cases, _ = prepared
    monkeypatch.setattr(raw, name, value)
    with pytest.raises(ValueError, match="budget"):
        raw.collect_windows([archive], cases[:1], metadata)


def test_native_trace_matches_npz_and_readonly_database(prepared, tmp_path, monkeypatch):
    base, data, reference, database, _, archive, _, _ = prepared
    output = tmp_path / "trace"
    import lightgbm
    monkeypatch.setattr(lightgbm.LGBMClassifier, "fit", lambda *a, **kw: pytest.fail("unexpected training"))
    protected = {p: file_sha256(p) for p in (*data.iterdir(), database, archive, SERVING / "robot_pdm_enhanced.txt")}
    report = runner.trace(base, data, output, SERVING, reference, database)
    assert report["all_cases_matched"] and len(report["results"]) == 6
    assert not report["model_trained"] and not report["official_validation_read"]
    assert not report["operating_model_read"] and not report["automatic_promotion"]
    assert report["plan"] == json.loads((output / "run_plan.json").read_text())
    assert report == json.loads((output / "raw_trace.json").read_text())
    assert all(all(r["checks"].values()) for r in report["results"])
    assert all(not r["label_event_time_verified"] and not r["physical_units_verified"] for r in report["results"])
    assert protected == {p: file_sha256(p) for p in protected}
    assert json.loads((output / "training_events.jsonl").read_text().splitlines()[-1])["event"] == "raw_trace_completed"


@pytest.mark.parametrize("kind", ["database", "reference", "archive", "holdout_scope"])
def test_wrong_provenance_or_scope_prevents_success(prepared, tmp_path, kind):
    base, data, reference, database, _, archive, _, _ = prepared
    if kind == "database":
        with database.open("ab") as stream:
            stream.write(b"changed")
    elif kind == "reference":
        value = json.loads(reference.read_text()); value["plan"]["lineage_sha256"]["training_windows"] = "bad"
        reference.write_text(json.dumps(value))
    elif kind == "archive":
        with archive.open("ab") as stream:
            stream.write(b"changed")
    else:
        value = json.loads(reference.read_text()); value["plan"]["partitions"][0]["fit_assets"] = ["other"]
        reference.write_text(json.dumps(value))
    output = tmp_path / "wrong"
    with pytest.raises(ValueError):
        runner.trace(base, data, output, SERVING, reference, database)
    assert not (output / "raw_trace.json").exists()


def test_input_change_keeps_plan_and_failure_log_without_completion(prepared, tmp_path, monkeypatch):
    base, data, reference, database, _, _, _, _ = prepared
    original = runner.collect_windows

    def changed(*a, **kw):
        result = original(*a, **kw)
        reference.write_text(reference.read_text() + " ")
        return result

    monkeypatch.setattr(runner, "collect_windows", changed)
    output = tmp_path / "changed"
    with pytest.raises(ValueError, match="changed during"):
        runner.trace(base, data, output, SERVING, reference, database)
    assert (output / "run_plan.json").exists() and not (output / "raw_trace.json").exists()
    assert json.loads((output / "training_events.jsonl").read_text().splitlines()[-1])["event"] == "raw_trace_failed"
    with pytest.raises(ValueError, match="new directory"):
        runner.trace(base, data, output, SERVING, reference, database)
