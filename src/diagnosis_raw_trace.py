"""Bounded raw-record reconstruction for explicitly selected robot/target cases."""
from __future__ import annotations

import hashlib
import heapq
import json
from pathlib import Path
import zipfile

import numpy as np

from build_enhanced_dataset import DYN, STAT_NUM, parse_record
from diagnosis_record_quality import record_quality
from diagnosis_temporal import _utc_ns, history_span_bound
from pdm_runtime import MODEL_DYN_IDX

MAX_JSON_BYTES = 8 * 1024**2
MAX_MEMBERS_PER_ARCHIVE = 200000
MAX_JSON_RECORDS = 1000000
MAX_CANDIDATES_PER_CASE = 10000


def collect_windows(archives: list[Path], cases: list[dict], metadata: dict):
    if not 1 <= len(cases) <= 6 or len({(c["asset"], c["target_ns"]) for c in cases}) != len(cases):
        raise ValueError("trace requires at most six unique robot/target cases")
    bound = history_span_bound(metadata)
    span = bound["history_span_upper_bound_ns"]
    states = [{"case": case, "seen": set(), "history": [], "target": None} for case in cases]
    assets = {case["asset"] for case in cases}
    counts = {"json_records_scanned": 0, "selected_asset_records": 0, "retained_case_points": 0}
    for path in archives:
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            if len(members) > MAX_MEMBERS_PER_ARCHIVE:
                raise ValueError("archive member budget exceeded")
            for member in members:
                if not member.filename.endswith(".json"):
                    continue
                counts["json_records_scanned"] += 1
                if counts["json_records_scanned"] > MAX_JSON_RECORDS or member.file_size > MAX_JSON_BYTES:
                    raise ValueError("raw JSON scan budget exceeded")
                payload = archive.read(member)
                document = json.loads(payload.decode("utf-8"))
                if not isinstance(document, dict):
                    raise ValueError("raw JSON must be an object")
                if document.get("deviceId") not in assets:
                    continue
                counts["selected_asset_records"] += 1
                record = parse_record(document)
                if record["errorCode"] is None:
                    continue  # The dataset builder also excludes missing-label records from history.
                stamp = _utc_ns(record["createdAt"])
                relevant = [state for state in states if state["case"]["asset"] == record["deviceId"]
                            and state["case"]["target_ns"] - span <= stamp <= state["case"]["target_ns"]]
                if not relevant:
                    continue
                quality = record_quality(document, record, metadata)
                unassigned = record["errorCode"] == "NOT_ASSIGNED"
                if (not quality["dynamic_usable"] or (not unassigned and not quality["target_context_usable"])
                        or (not unassigned and record["errorCode"] not in metadata["err_map"])):
                    raise ValueError("relevant raw record differs from strict frozen build contract")
                error = document.get("errorData", {})
                point = {"timestamp_ns": stamp, "record": record, "archive": path.name,
                         "member": member.filename, "json_sha256": hashlib.sha256(payload).hexdigest(),
                         "timestamp_field": "createdAt" if document.get("createdAt") else "lastUpdateTime",
                         "error_data_keys": sorted(error) if isinstance(error, dict) else []}
                for state in relevant:
                    if stamp in state["seen"]:
                        raise ValueError("duplicate accepted raw robot/timestamp in trace interval")
                    state["seen"].add(stamp)
                    if len(state["seen"]) > MAX_CANDIDATES_PER_CASE:
                        raise ValueError("candidate record budget exceeded")
                    if stamp == state["case"]["target_ns"]:
                        state["target"] = point
                    elif len(state["history"]) < 30:
                        heapq.heappush(state["history"], (stamp, point))
                    elif stamp > state["history"][0][0]:
                        heapq.heapreplace(state["history"], (stamp, point))
    windows = []
    for state in states:
        if state["target"] is None or len(state["history"]) != 30:
            raise ValueError("target or complete 30-observation raw history not found")
        history = [point for _, point in sorted(state["history"])]
        times = [p["timestamp_ns"] for p in history] + [state["target"]["timestamp_ns"]]
        gaps = [right - left for left, right in zip(times, times[1:])]
        if any(g <= 0 or g > bound["max_adjacent_gap_ns"] for g in gaps):
            raise ValueError("raw history/target violates the declared adjacent-gap contract")
        windows.append({"case": state["case"], "history": history, "target": state["target"],
                        "history_span_seconds": (times[-1] - times[0]) / 1e9,
                        "target_gap_seconds": gaps[-1] / 1e9, "max_gap_seconds": max(gaps) / 1e9,
                        "candidate_records": len(state["seen"])})
    counts["retained_case_points"] = len(windows) * 31
    return windows, counts


def reconstruct(window, metadata):
    end = window["target"]["record"]
    if end["errorCode"] not in metadata["err_map"]:
        raise ValueError("trace target must have a declared assigned label")
    history = np.array([[p["record"][field] for field in DYN] for p in window["history"]], dtype="f4")
    context = np.array([end[field] for field in STAT_NUM] +
                       [metadata["devtype_map"][end["deviceType"]], metadata["mainstate_map"][end["mainState"]]], dtype="f4")
    current = np.array([end[field] for field in DYN], dtype="f4")
    return history, context, metadata["err_map"][end["errorCode"]], current


def window_summary(window, history, current):
    points = window["history"] + [window["target"]]
    target = window["target"]
    changed = [name for name, old, new in zip(DYN, history[-1], current) if old != new]
    return {"history_start_ns": points[0]["timestamp_ns"], "history_end_ns": points[-2]["timestamp_ns"],
            "target_ns": target["timestamp_ns"], "history_observations": 30,
            "history_span_seconds": window["history_span_seconds"],
            "target_gap_seconds": window["target_gap_seconds"], "max_gap_seconds": window["max_gap_seconds"],
            "candidate_records_in_bounded_interval": window["candidate_records"],
            "target_observation_in_history": False,
            "target_vs_last_history_changed_fields": changed,
            "changed_model_sensor_fields": [DYN[i] for i in MODEL_DYN_IDX if DYN[i] in changed],
            "history_unassigned_records": sum(p["record"]["errorCode"] == "NOT_ASSIGNED" for p in window["history"]),
            "history_time_digest_sha256": hashlib.sha256(np.array([p["timestamp_ns"] for p in points[:-1]], dtype="<i8").tobytes()).hexdigest(),
            "source_archives": sorted({p["archive"] for p in points}),
            "target_source": {k: target[k] for k in ("archive", "member", "json_sha256", "timestamp_field", "error_data_keys")},
            "label_event_time_verified": False, "error_description_interpreted": False, "physical_units_verified": False}
