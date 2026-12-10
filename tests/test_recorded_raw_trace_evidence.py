"""Published trace consistency; CI does not independently rescan private raw ZIPs."""
from datetime import datetime
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/experiments/diagnosis-raw-trace-20261210"
PREVIOUS = ROOT / "docs/experiments/diagnosis-conflicts-20261209"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def recorded():
    return read(EVIDENCE / "raw_trace.json")


def test_frozen_lineage_and_exact_predeclared_cases(recorded):
    plan = recorded["plan"]
    assert plan == read(EVIDENCE / "run_plan.json")
    hashes = plan["lineage_sha256"]
    previous = read(PREVIOUS / "conflict_audit.json")
    view = read(PREVIOUS / "split-100-full.json")
    assert hashes["reference_report"] == digest(PREVIOUS / "conflict_audit.json")
    assert hashes["conflict_view"] == digest(PREVIOUS / "split-100-full.json")
    assert hashes["conflict_database"] == view["database_sha256"]
    assert all(hashes[k] == previous["plan"]["lineage_sha256"][k]
               for k in ("training_windows", "dataset_metadata"))
    for name, value in hashes.items():
        if name.endswith(".py"):
            assert len(bytes.fromhex(value)) == 32
    part = next(p for p in previous["plan"]["partitions"] if p["split_seed"] == 100)
    expected = []
    for example in view["other_conflict_examples"][:3]:
        labels = set()
        for row in example["observations"]:
            if row["class_name"] in labels:
                continue
            labels.add(row["class_name"])
            expected.append((row["first_dataset_row"], row["asset"], row["class_name"],
                             example["pattern_id"], example["fingerprint_hex"]))
            if len(labels) == 2:
                break
    cases = plan["cases"]
    assert len(cases) == len({c["source_row"] for c in cases}) == 6
    assert [(c["source_row"], c["asset"], c["class_name"], c["pattern_id"], c["fingerprint_hex"])
            for c in cases] == expected
    assert all(c["asset"] in part["fit_assets"] for c in cases)
    assert len({c["asset"] for c in cases}) == 3


def test_all_six_reconstructions_and_source_time_bounds(recorded):
    manifest = {a["archive"]: a for a in recorded["plan"]["training_archives"]}
    assert len(manifest) == 50
    assert sum(a["bytes"] for a in manifest.values()) <= recorded["plan"]["max_compressed_archive_bytes"]
    assert [r["case"] for r in recorded["results"]] == recorded["plan"]["cases"]
    check_names = {"history_matches_npz", "target_context_matches_npz", "target_label_matches_npz",
                   "features_match_saved_database_payload"}
    for row in recorded["results"]:
        assert set(row["checks"]) == check_names and all(row["checks"].values())
        assert row["history_start_ns"] < row["history_end_ns"] < row["target_ns"] == row["case"]["target_ns"]
        assert row["history_observations"] == 30 and not row["target_observation_in_history"]
        assert row["history_span_seconds"] == (row["target_ns"] - row["history_start_ns"]) / 1e9
        assert row["target_gap_seconds"] == (row["target_ns"] - row["history_end_ns"]) / 1e9
        assert 0 < row["target_gap_seconds"] <= row["max_gap_seconds"] <= 60
        assert 31 <= row["candidate_records_in_bounded_interval"] <= 10000
        assert len(bytes.fromhex(row["history_time_digest_sha256"])) == 32
        source = row["target_source"]
        assert source["archive"] in row["source_archives"]
        assert all(a in manifest for a in row["source_archives"])
        assert source["timestamp_field"] == "createdAt" and source["member"].endswith(".json")
        assert len(bytes.fromhex(source["json_sha256"])) == 32
        assert source["error_data_keys"] == ["errorCode", "errorState", "errorStatementLong"]


def test_recorded_sensor_difference_is_not_relabeling_or_performance(recorded):
    assert recorded["scan"] == {"json_records_scanned": 939144, "selected_asset_records": 146893,
                                "retained_case_points": 186}
    changed = [r for r in recorded["results"] if r["target_vs_last_history_changed_fields"]]
    assert len(changed) == 1 and changed[0]["case"]["source_row"] == 458052
    assert changed[0]["target_vs_last_history_changed_fields"] == changed[0]["changed_model_sensor_fields"] == ["obstacle"]
    assert [r["history_unassigned_records"] for r in recorded["results"]] == [0, 0, 0, 0, 2, 5]
    assert all(not r[k] for r in recorded["results"]
               for k in ("label_event_time_verified", "error_description_interpreted", "physical_units_verified"))
    assert recorded["all_cases_matched"] and recorded["input_hashes_unchanged"]
    assert all(not recorded[k] for k in ("model_trained", "model_performance_evaluated", "official_validation_read",
                                        "operating_model_read", "automatic_promotion"))
    assert not recorded["plan"]["label_or_window_changed"] and not recorded["plan"]["source_archives_extracted"]
    assert recorded["resources"]["elapsed_seconds"] > 0 and recorded["resources"]["process_peak_rss_bytes"] > 0
    assert "record_time_not_verified_fault_onset_time" in recorded["limitations"]


def test_trace_log_plan_precedes_completion(recorded):
    events = [json.loads(line) for line in (EVIDENCE / "training_events.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events] == ["raw_trace_started", "raw_trace_completed"]
    assert events[0]["plan"] == recorded["plan"]
    assert events[-1]["cases"] == 6 and events[-1]["all_cases_matched"]
    times = [datetime.fromisoformat(e["time_utc"]) for e in events]
    assert datetime.fromisoformat(recorded["plan"]["created_at_utc"]) <= times[0]
    assert times[0] <= datetime.fromisoformat(recorded["completed_at_utc"]) <= times[1]
    assert "Tracing 6 fixed fit cases through 50 frozen Training archives" in (EVIDENCE / "trace.log").read_text()
