"""Trace a fixed small set of fit conflicts to frozen Training JSON archives."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import resource
import sqlite3
import sys
import time

import numpy as np

from audit_diagnosis_temporal import load_descriptors
from benchmark_diagnosis import validate_output, write_json
from build_enhanced_dataset import load_encoding_metadata
from diagnosis_collisions import canonical_features
from diagnosis_raw_trace import collect_windows, reconstruct, window_summary
from diagnosis_temporal import _utc_ns, history_span_bound
from pdm_runtime import make_feature_matrix
from train_diagnosis import ROOT, file_sha256, load_dataset, record_event

MAX_RAW_BYTES = 1536 * 1024**2
MAX_ARCHIVES = 64
MAX_ARCHIVE_BYTES = 3 * 1024**3


def select_cases(view, data, target_times, metadata, fit_assets):
    examples = view.get("other_conflict_examples", [])[:3]
    if len(examples) != 3:
        raise ValueError("trace scope requires the first three saved full-feature conflict examples")
    cases = []
    for example in examples:
        selected = []
        for row in example["observations"]:
            if row["class_name"] not in {r["class_name"] for r in selected}:
                selected.append(row)
            if len(selected) == 2:
                break
        if len(selected) != 2:
            raise ValueError("a conflict trace needs two different labels")
        for row in selected:
            index = row["first_dataset_row"]
            if (isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(data["y"])
                    or row["asset"] not in fit_assets or str(data["groups"][index]) != row["asset"]
                    or int(data["y"][index]) != metadata["err_map"].get(row["class_name"])):
                raise ValueError("saved source row/label/fit robot does not match the NPZ")
            cases.append({"source_row": index, "asset": row["asset"], "class_name": row["class_name"],
                          "target_time": str(target_times[index]), "target_ns": _utc_ns(str(target_times[index])),
                          "pattern_id": example["pattern_id"], "fingerprint_hex": example["fingerprint_hex"]})
    if len({c["source_row"] for c in cases}) != len(cases):
        raise ValueError("duplicate source rows in trace scope")
    return cases


def trace(base_dir: Path, data_dir: Path, output: Path, serving_dir: Path, reference: Path, database: Path):
    validate_output(data_dir, output, serving_dir)
    for source in (base_dir.resolve(), database.parent.resolve()):
        if output.resolve() == source or output.resolve() in source.parents or source in output.resolve().parents:
            raise ValueError("trace output must be separate from raw sources and audit databases")
    view_path = reference.parent / "split-100-full.json"
    paths = {"training_windows": data_dir / "enhanced_train.npz", "dataset_metadata": data_dir / "enhanced_meta.json",
             "reference_report": reference, "conflict_view": view_path, "conflict_database": database}
    paths.update({name: ROOT / "src" / name for name in
                  ("trace_diagnosis_raw.py", "diagnosis_raw_trace.py", "build_enhanced_dataset.py",
                   "diagnosis_record_quality.py", "audit_diagnosis_source.py", "diagnosis_temporal.py",
                   "audit_diagnosis_temporal.py", "inspect_diagnosis_dataset.py", "diagnosis_collisions.py",
                   "pdm_runtime.py", "train_diagnosis.py")})
    hashes = {key: file_sha256(path) for key, path in paths.items()}
    root = json.loads(reference.read_bytes())
    view = json.loads(view_path.read_bytes())
    matches = [r for r in root.get("results", []) if r.get("split_seed") == 100 and r.get("feature_policy") == "full"]
    if (root.get("schema") != "servicerobot.diagnosis.conflict_audit.v1" or len(matches) != 1
            or matches[0]["report_sha256"] != hashes["conflict_view"]
            or view.get("schema") != "servicerobot.diagnosis.feature_conflicts.v1"
            or view.get("split_seed") != 100 or view.get("feature_policy") != "full"
            or view["database_sha256"] != hashes["conflict_database"]
            or any(root.get("plan", {}).get("lineage_sha256", {}).get(k) != hashes[k]
                   for k in ("training_windows", "dataset_metadata"))):
        raise ValueError("trace reference/database/input hash chain does not match")
    metadata, _ = load_encoding_metadata(paths["dataset_metadata"])
    bound = history_span_bound(metadata)
    history = metadata.get("history_policy", {})
    if (history.get("mode") != "experimental_unassigned_dynamic_history_only"
            or metadata.get("build_scope", {}).get("mode") != "training_only"):
        raise ValueError("trace requires the frozen strict Training-only history build")
    descriptors, layout, descriptor_bytes = load_descriptors(paths["training_windows"])
    if layout["estimates"]["required_array_payload_bytes"] > MAX_RAW_BYTES:
        raise ValueError("raw NPZ payload exceeds trace memory budget")
    data = load_dataset(paths["training_windows"], with_features=False)
    if not np.array_equal(data["y"], descriptors["y"]) or not np.array_equal(data["groups"], descriptors["groups"]):
        raise ValueError("trace descriptors differ from the loaded windows")
    times = descriptors["target_times"]
    del descriptors
    fit_assets = next(p["fit_assets"] for p in root["plan"]["partitions"] if p["split_seed"] == 100)
    cases = select_cases(view, data, times, metadata, fit_assets)
    del times
    assets = np.unique(data["groups"]).tolist()
    payloads = {}
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("PRAGMA query_only=ON")
        for case in cases:
            row = connection.execute("SELECT payload,digest FROM patterns WHERE id=?", (case["pattern_id"],)).fetchone()
            first = connection.execute("SELECT first_row FROM counts WHERE pattern=? AND label=? AND asset=?",
                (case["pattern_id"], metadata["err_map"][case["class_name"]], assets.index(case["asset"]))).fetchone()
            feature = canonical_features(make_feature_matrix(data["X"][[case["source_row"]]], data["S"][[case["source_row"]]]))
            if not row or not first or first[0] != case["source_row"] or row[0] != feature[0].tobytes() or row[1].hex() != case["fingerprint_hex"]:
                raise ValueError("saved database pattern/source pointer does not match NPZ features")
            payloads[case["source_row"]] = row[0]
    manifest = history.get("training_archives", [])
    if (not 1 <= len(manifest) <= MAX_ARCHIVES or sum(r["bytes"] for r in manifest) > MAX_ARCHIVE_BYTES
            or len({r["archive"] for r in manifest}) != len(manifest)):
        raise ValueError("frozen raw archive manifest exceeds trace scope")
    folder = base_dir / "Training/02.라벨링데이터"
    archives = []
    for item in manifest:
        if Path(item["archive"]).name != item["archive"] or not item["archive"].endswith(".zip"):
            raise ValueError("invalid archive name in frozen manifest")
        path = folder / item["archive"]
        if path.stat().st_size != item["bytes"] or file_sha256(path) != item["sha256"]:
            raise ValueError("raw archive differs from the frozen build manifest")
        archives.append(path)
    plan = {"schema": "servicerobot.diagnosis.raw_trace_plan.v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "first_three_split100_full_conflicts_two_labels_each_fit_only", "cases": cases,
            "lineage_sha256": hashes, "training_archives": manifest, "history_bound": bound,
            "archive_coverage": "entire_frozen_Training_manifest_streamed; only_declared_case_intervals_retained",
            "max_raw_payload_bytes": MAX_RAW_BYTES, "descriptor_payload_bytes": descriptor_bytes,
            "max_archives": MAX_ARCHIVES, "max_compressed_archive_bytes": MAX_ARCHIVE_BYTES,
            "max_json_bytes": 8 * 1024**2, "max_json_records": 1000000,
            "max_candidates_per_case": 10000, "max_retained_points_per_case": 31,
            "source_archives_extracted": False, "label_or_window_changed": False}
    validate_output(data_dir, output, serving_dir)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run_plan.json", plan)
    record_event(output, "raw_trace_started", plan=plan)
    started = time.monotonic()
    try:
        print(f"Tracing {len(cases)} fixed fit cases through {len(archives)} frozen Training archives", flush=True)
        windows, counts = collect_windows(archives, cases, metadata)
        results = []
        for window in windows:
            case = window["case"]
            index = case["source_row"]
            raw_x, raw_s, raw_y, current = reconstruct(window, metadata)
            features = canonical_features(make_feature_matrix(raw_x[None], raw_s[None]))[0].tobytes()
            checks = {"history_matches_npz": bool(np.array_equal(raw_x, data["X"][index])),
                      "target_context_matches_npz": bool(np.array_equal(raw_s, data["S"][index])),
                      "target_label_matches_npz": int(raw_y) == int(data["y"][index]),
                      "features_match_saved_database_payload": features == payloads[index]}
            results.append({"case": case, "checks": checks, **window_summary(window, raw_x, current)})
        if hashes != {key: file_sha256(path) for key, path in paths.items()} or any(
                file_sha256(path) != item["sha256"] for path, item in zip(archives, manifest)):
            raise ValueError("trace inputs or raw archives changed during execution")
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = {"schema": "servicerobot.diagnosis.raw_trace.v1", "plan": plan, "results": results, "scan": counts,
                  "completed_at_utc": datetime.now(timezone.utc).isoformat(), "input_hashes_unchanged": True,
                  "all_cases_matched": all(all(r["checks"].values()) for r in results),
                  "model_trained": False, "model_performance_evaluated": False, "official_validation_read": False,
                  "operating_model_read": False, "automatic_promotion": False,
                  "resources": {"elapsed_seconds": round(time.monotonic() - started, 4),
                                "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024},
                  "limitations": ["six_selected_fit_representatives_not_random_or_whole_dataset_alignment_audit",
                                  "record_time_not_verified_fault_onset_time", "units_and_error_semantics_not_interpreted",
                                  "target_dynamic_difference_not_proof_of_predictive_utility",
                                  "memory_budgets_not_peak_ram_guarantees; one_ZIP_directory_is_loaded"]}
        write_json(output / "raw_trace.json", report)
        record_event(output, "raw_trace_completed", cases=len(results), all_cases_matched=report["all_cases_matched"])
        return report
    except Exception as error:
        record_event(output, "raw_trace_failed", error_type=type(error).__name__, detail=str(error))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--serving-dir", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    result = trace(args.base_dir, args.data_dir, args.output, args.serving_dir, args.reference, args.database)
    raise SystemExit(0 if result["all_cases_matched"] else 2)


if __name__ == "__main__":
    main()
