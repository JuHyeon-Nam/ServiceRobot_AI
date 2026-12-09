"""Disk-backed exact feature/label conflicts, with payload-verified hash buckets."""
from __future__ import annotations

import hashlib
from numbers import Integral
from pathlib import Path
import sqlite3

import numpy as np


def fingerprint(payload: bytes) -> bytes:
    return hashlib.sha256(payload).digest()


def canonical_features(features):
    values = np.asarray(features)
    if values.ndim != 2 or values.shape[1] != 249 or values.dtype.kind != "f" or values.dtype.itemsize != 4:
        raise ValueError("conflict audit requires float32 (n, 249) features")
    if not np.isfinite(values).all():
        raise ValueError("conflict audit requires finite features")
    result = np.array(values, dtype="<f4", order="C", copy=True)
    result[result == 0] = 0.0  # Treat signed zero as the same numeric input.
    return result


def audit_batches(batches, names, assets, database: Path, *, database_bytes=2 * 1024**3,
                  cache_mib=8, batch_rows=4096, bucket_limit=64, examples=5):
    limits = ((database_bytes, 65536, 8 * 1024**3), (cache_mib, 1, 64),
              (batch_rows, 1, 4096), (bucket_limit, 1, 64), (examples, 0, 20))
    if any(isinstance(v, bool) or not isinstance(v, Integral) or not low <= v <= high for v, low, high in limits):
        raise ValueError("invalid collision audit resource limits")
    if database_bytes % 4096:
        raise ValueError("database byte budget must be page aligned")
    for values in (names, assets):
        if (not isinstance(values, list) or not values
                or any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in values)
                or len(set(values)) != len(values)):
            raise ValueError("class and robot names must be unique canonical strings")
    if any(v.lower() in {"none", "null", "nan", "nat"} for v in assets):
        raise ValueError("robot IDs must not be missing-value strings")
    if "정상" not in names or "E-INF-E" not in names:
        raise ValueError("focus and normal classes must be declared")
    absolute = database.absolute()
    if any(p.is_symlink() for p in (absolute, *absolute.parents)):
        raise ValueError("database path must not use symlinks")
    with database.open("xb"):
        pass
    connection = sqlite3.connect(database)
    rows, last_index, digest_collisions = 0, -1, 0
    try:
        connection.execute("PRAGMA page_size=4096")
        connection.execute(f"PRAGMA max_page_count={int(database_bytes) // 4096}")
        connection.execute(f"PRAGMA cache_size=-{int(cache_mib) * 1024}")
        connection.execute("PRAGMA temp_store=FILE")
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.executescript("""
            CREATE TABLE patterns(id INTEGER PRIMARY KEY, digest BLOB NOT NULL, payload BLOB NOT NULL);
            CREATE INDEX digest_index ON patterns(digest);
            CREATE TABLE counts(pattern INTEGER, label INTEGER, asset INTEGER, n INTEGER, first_row INTEGER,
                                PRIMARY KEY(pattern,label,asset)) WITHOUT ROWID;
        """)
        for features, labels, robots, indices in batches:
            matrix = canonical_features(features)
            labels, robots, indices = map(np.asarray, (labels, robots, indices))
            n = len(matrix)
            if not 0 < n <= batch_rows:
                raise ValueError("batch row budget exceeded or empty batch")
            for values, maximum in ((labels, len(names)), (robots, len(assets))):
                if (values.shape != (n,) or values.dtype.kind not in "iu"
                        or (values < 0).any() or (values >= maximum).any()):
                    raise ValueError("batch labels and robot indices must be aligned valid integers")
            if (indices.shape != (n,) or indices.dtype.kind not in "iu"
                    or int(indices[0]) <= last_index or np.any(indices[1:] <= indices[:-1])):
                raise ValueError("source indices must be strictly increasing across batches")
            for values, label, asset, index in zip(matrix, labels, robots, indices):
                payload = values.tobytes()
                digest = fingerprint(payload)
                if not isinstance(digest, bytes) or len(digest) != 32:
                    raise ValueError("feature fingerprint must be a 32-byte digest")
                matches = connection.execute("SELECT id,payload FROM patterns WHERE digest=?", (digest,)).fetchall()
                pattern = next((key for key, stored in matches if stored == payload), None)
                if pattern is None:
                    if len(matches) >= bucket_limit:
                        raise ValueError("hash bucket content-verification budget exceeded")
                    digest_collisions += bool(matches)
                    pattern = connection.execute("INSERT INTO patterns(digest,payload) VALUES(?,?)",
                                                 (digest, payload)).lastrowid
                connection.execute("""INSERT INTO counts VALUES(?,?,?,?,?)
                    ON CONFLICT(pattern,label,asset) DO UPDATE SET n=n+1""",
                                   (pattern, int(label), int(asset), 1, int(index)))
            connection.commit()
            rows += n
            last_index = int(indices[-1])
        if not rows:
            raise ValueError("no fit feature rows were audited")
        patterns = connection.execute("SELECT COUNT(*) FROM patterns").fetchone()[0]
        duplicated = connection.execute("SELECT COUNT(*) FROM (SELECT pattern FROM counts GROUP BY pattern HAVING SUM(n)>1)").fetchone()[0]
        report = {"schema": "servicerobot.diagnosis.feature_conflicts.v1", "rows": rows,
                  "exact_input_patterns": patterns, "repeated_rows_beyond_first": rows - patterns,
                  "duplicated_patterns": duplicated, "conflicting_patterns": 0, "rows_in_conflicting_patterns": 0,
                  "within_robot_conflicting_patterns": 0, "across_robot_conflicting_patterns": 0,
                  "class_rows_in_conflicting_patterns": dict.fromkeys(names, 0),
                  "digest_collision_patterns_separated": digest_collisions,
                  "focus_normal": {"patterns": 0, "rows": 0, "within_robot_patterns": 0,
                                   "across_robot_patterns": 0, "class_rows": {"E-INF-E": 0, "정상": 0}, "examples": []},
                  "other_conflict_examples": [],
                  "equality": "finite_float32_numeric_equality; little_endian_bytes; signed_zero_canonicalized; no_rounding",
                  "fingerprint": "sha256_bucket_then_full_payload_byte_verification",
                  "resources": {"batch_rows": int(batch_rows), "sqlite_cache_mib": int(cache_mib),
                                "database_page_budget_bytes": int(database_bytes), "hash_bucket_limit": int(bucket_limit)},
                  "limitations": ["counts_are_overlapping_windows_not_independent_failure_events",
                                  "conflicting_targets_do_not_prove_label_errors_or_cause",
                                  "no_conflict_does_not_prove_observability_or_generalization",
                                  "no_model_metric_or_population_error_bound",
                                  "cache_and_main_database_caps_not_peak_ram_or_total_disk_guarantees"]}
        ambiguous = connection.execute("SELECT pattern FROM counts GROUP BY pattern HAVING COUNT(DISTINCT label)>1")
        for (pattern,) in ambiguous:
            observations = connection.execute("SELECT label,asset,n,first_row FROM counts WHERE pattern=? ORDER BY label,asset",
                                               (pattern,)).fetchall()
            by_label, by_asset = {}, {}
            for label, asset, count, _ in observations:
                by_label[label] = by_label.get(label, 0) + count
                by_asset.setdefault(asset, set()).add(label)
                report["class_rows_in_conflicting_patterns"][names[label]] += count
            report["conflicting_patterns"] += 1
            report["rows_in_conflicting_patterns"] += sum(by_label.values())
            report["within_robot_conflicting_patterns"] += any(len(v) > 1 for v in by_asset.values())
            report["across_robot_conflicting_patterns"] += len(by_asset) > 1
            pair = {names.index("E-INF-E"), names.index("정상")}
            focused = pair <= set(by_label)
            if focused:
                focus = report["focus_normal"]
                focus["patterns"] += 1
                focus["rows"] += sum(by_label[label] for label in pair)
                for label in pair:
                    focus["class_rows"][names[label]] += by_label[label]
                focus["within_robot_patterns"] += any(pair <= v for v in by_asset.values())
                focus["across_robot_patterns"] += len({a for l, a, _, _ in observations if l in pair}) > 1
            target = report["focus_normal"]["examples"] if focused else report["other_conflict_examples"]
            if len(target) < examples:
                digest = connection.execute("SELECT digest FROM patterns WHERE id=?", (pattern,)).fetchone()[0]
                target.append({"pattern_id": pattern, "fingerprint_hex": digest.hex(),
                               "observations": [{"class_name": names[l], "asset": assets[a], "rows": n,
                                                 "first_dataset_row": first} for l, a, n, first in observations]})
        report["resources"]["database_file_bytes"] = database.stat().st_size
        return report
    finally:
        connection.close()
