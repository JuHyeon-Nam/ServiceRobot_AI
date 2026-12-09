"""Published audit consistency, not independent raw-data reproduction in CI."""
from datetime import datetime
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/experiments/diagnosis-conflicts-20261209"


def read(name):
    return json.loads((EVIDENCE / name).read_text())


@pytest.fixture(scope="module")
def recorded():
    return read("conflict_audit.json")


def test_plan_and_lineage_keep_fit_only_scope(recorded):
    plan = recorded["plan"]
    assert plan == read("run_plan.json")
    reference = ROOT / "docs/experiments/diagnosis-ablation-20261208/ablation_report.json"
    assert hashlib.sha256(reference.read_bytes()).hexdigest() == plan["lineage_sha256"]["reference_report"]
    previous = json.loads(reference.read_text())["plan"]["lineage_sha256"]
    assert all(plan["lineage_sha256"][k] == previous[k] for k in ("training_windows", "dataset_metadata"))
    assert plan["holdout_feature_rows_audited"] == 0 and not plan["label_or_robot_in_fingerprint"]
    assert not plan["policy_search"] and plan["raw_training_arrays_loaded"]
    assert len(plan["feature_names"]) == 249 and len(recorded["results"]) == 4
    assert not recorded["model_trained"] and not recorded["model_performance_evaluated"]
    assert not recorded["official_validation_read"] and not recorded["operating_model_read"]
    assert not recorded["automatic_promotion"] and recorded["input_hashes_unchanged"]


def test_count_constraints_examples_and_policy_coarsening(recorded):
    views = {}
    for item in recorded["results"]:
        path = EVIDENCE / item["report_file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["report_sha256"]
        view = json.loads(path.read_text())
        part = next(p for p in recorded["plan"]["partitions"] if p["split_seed"] == item["split_seed"])
        assert view["rows"] == item["rows"] == part["fit_rows"]
        assert view["repeated_rows_beyond_first"] == view["rows"] - view["exact_input_patterns"]
        assert 0 <= view["conflicting_patterns"] <= view["duplicated_patterns"] <= view["exact_input_patterns"]
        assert sum(view["class_rows_in_conflicting_patterns"].values()) == view["rows_in_conflicting_patterns"]
        assert view["rows_in_conflicting_patterns"] >= 2 * view["conflicting_patterns"]
        for name, count in view["class_rows_in_conflicting_patterns"].items():
            assert 0 <= count <= part["fit_support"]["per_class"][name]["rows"]
        assert view["focus_normal"] == item["focus_normal"]
        assert view["focus_normal"]["patterns"] == view["focus_normal"]["rows"] == 0
        assert not view["focus_normal"]["examples"]
        assert view["digest_collision_patterns_separated"] == 0
        assert view["resources"]["database_file_bytes"] <= view["resources"]["database_page_budget_bytes"]
        for example in view["other_conflict_examples"]:
            assert len(bytes.fromhex(example["fingerprint_hex"])) == 32
            assert len({r["class_name"] for r in example["observations"]}) >= 2
            assert all(r["asset"] in part["fit_assets"] and r["rows"] > 0
                       and 0 <= r["first_dataset_row"] < 807665 for r in example["observations"])
        views[(item["split_seed"], item["feature_policy"])] = view
    for seed in (100, 2026):
        full, masked = views[(seed, "full")], views[(seed, "without_usage_context")]
        assert masked["exact_input_patterns"] <= full["exact_input_patterns"]
        assert masked["rows_in_conflicting_patterns"] >= full["rows_in_conflicting_patterns"]


def test_readonly_database_and_source_trace_verification_links(recorded):
    verification = read("trace_verification.json")
    assert verification["audit_report_sha256"] == hashlib.sha256((EVIDENCE / "conflict_audit.json").read_bytes()).hexdigest()
    assert verification["training_windows_sha256"] == recorded["plan"]["lineage_sha256"]["training_windows"]
    assert verification["input_hash_unchanged"] and not verification["model_trained"]
    assert "not all audited rows" in verification["scope"]
    for check, result in zip(verification["checks"], recorded["results"]):
        assert (check["split_seed"], check["feature_policy"]) == (result["split_seed"], result["feature_policy"])
        assert check["report_sha256"] == result["report_sha256"]
        assert check["database_hash_verified"] and check["sql_count_totals_verified"]
        assert check["conflicting_patterns_verified"] == result["conflicting_patterns"]
        assert check["class_robot_representatives_recomputed"] >= 2 * result["conflicting_patterns"]


def test_audit_log_plan_and_completions(recorded):
    rows = [json.loads(line) for line in (EVIDENCE / "training_events.jsonl").read_text().splitlines()]
    assert rows[0]["event"] == "conflict_audit_started" and rows[0]["plan"] == recorded["plan"]
    assert rows[-1]["event"] == "conflict_audit_completed" and rows[-1]["completed_views"] == 4
    completed = [r for r in rows if r["event"] == "conflict_view_completed"]
    assert len(completed) == 4
    for event, result in zip(completed, recorded["results"]):
        assert all(event[key] == result[key] for key in ("split_seed", "feature_policy", "rows", "conflicting_patterns"))
    times = [datetime.fromisoformat(r["time_utc"]) for r in rows]
    assert times == sorted(times) and datetime.fromisoformat(recorded["plan"]["created_at_utc"]) <= times[0]
