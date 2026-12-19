"""Sensitivity to removing one evaluated robot, without changing either fitted model."""
from fractions import Fraction

import numpy as np

from diagnosis_run_weights import ADJUSTED, BASE


def paired_cube(records, class_count, expected_rows):
    """Check sparse [actual, baseline, candidate, count] rows before narrowing to int64."""
    if (not isinstance(records, list) or type(expected_rows) is not int
            or not 0 < expected_rows <= np.iinfo(np.int64).max):
        raise ValueError("expected bounded nonempty robot counts")
    cube = np.zeros((class_count,) * 3, dtype=np.int64)
    remaining = expected_rows
    for record in records:
        if (not isinstance(record, list) or len(record) != 4
                or any(type(i) is not int or not 0 <= i < class_count for i in record[:3])):
            raise ValueError("invalid paired class indices")
        i, b, c, count = record
        if type(count) is not int or not 0 < count <= remaining or cube[i, b, c]:
            raise ValueError("invalid or duplicate paired count")
        cube[i, b, c] = count
        remaining -= count
    if remaining:
        raise ValueError("robot row total differs")
    return cube


def _scores(matrix, normal):
    support, predicted = matrix.sum(1).tolist(), matrix.sum(0).tolist()
    correct = matrix.diagonal().tolist()
    rows, healthy = sum(support), support[normal]
    faults = rows - healthy
    hits = sum(correct) - correct[normal]
    false_alarms = healthy - correct[normal]
    misses = predicted[normal] - correct[normal]
    f1 = [Fraction(2 * tp, t + p) if t + p else Fraction(0)
          for tp, t, p in zip(correct, support, predicted)]
    return {"accuracy": Fraction(sum(correct), rows), "macro_f1": sum(f1) / len(f1),
            "normal_false_alarm_rows": false_alarms, "fault_miss_rows": misses,
            "normal_false_alarm_rate": Fraction(false_alarms, healthy) if healthy else None,
            "fault_miss_rate": Fraction(misses, faults) if faults else None,
            "wrong_fault_type_rows": faults - hits - misses, "correct_fault_type_rows": hits}, f1


def _transitions(cube, normal):
    actual, before, after = np.nonzero(cube)
    counts = cube[actual, before, after]

    def count(mask):
        return int(counts[mask].sum())

    healthy, was_normal, now_normal = actual == normal, before == normal, after == normal
    return {"changed": count(before != after),
            "false_alarm_resolved": count(healthy & ~was_normal & now_normal),
            "false_alarm_new": count(healthy & was_normal & ~now_normal),
            "miss_resolved": count(~healthy & was_normal & ~now_normal),
            "miss_new": count(~healthy & ~was_normal & now_normal),
            "miss_resolved_to_correct_type": count(~healthy & was_normal & (after == actual)),
            "fault_type_gained": count(~healthy & (before != actual) & (after == actual)),
            "fault_type_lost": count(~healthy & (before == actual) & (after != actual))}


def _values(metrics):
    return {k: float(v) if isinstance(v, Fraction) else v for k, v in metrics.items()}


def _compare(cubes, names):
    normal = names.index("정상")
    cube = sum(cubes.values())
    support = cube.sum(axis=(1, 2)).tolist()
    robot_counts = np.sum([m.sum(axis=(1, 2)) > 0 for m in cubes.values()], axis=0).tolist()
    base, old_f1 = _scores(cube.sum(2), normal)
    candidate, new_f1 = _scores(cube.sum(1), normal)
    # Subtract rational scores before converting to floats: small changes can vanish at six decimals.
    delta = {k: candidate[k] - v if v is not None else None for k, v in base.items()}
    classes = {k: {"support": support[i], "robots": robot_counts[i],
                   "control_f1": float(old_f1[i]), "candidate_f1": float(new_f1[i]),
                   "delta_f1": float(new_f1[i] - old_f1[i])} for i, k in enumerate(names)}
    return {"robots": sorted(cubes), "rows": sum(support), "normal_rows": support[normal],
            "fault_rows": sum(support) - support[normal], "per_class": classes,
            "absent_classes": [k for k in names if not classes[k]["support"]],
            BASE: _values(base), ADJUSTED: _values(candidate), "delta": _values(delta),
            "transitions": _transitions(cube, normal)}


def sensitivity(cubes, names):
    """Summarize a single verified partition; no resplitting, refitting or pooling."""
    if len(cubes) < 2 or sum(int(c.sum(dtype=object)) for c in cubes.values()) > np.iinfo(np.int64).max:
        raise ValueError("expected at least two robots and bounded totals")
    full = _compare(cubes, names)
    per_robot = {k: _transitions(cube, names.index("정상")) for k, cube in cubes.items()}
    changed = full["transitions"]["changed"]
    peak = max(r["changed"] for r in per_robot.values())
    exclusions = {}
    for robot in sorted(cubes):
        row = _compare({k: v for k, v in cubes.items() if k != robot}, names)
        row["sign_reversed"] = {
            k: None if value is None or full["delta"][k] is None else value * full["delta"][k] < 0
            for k, value in row["delta"].items()}
        exclusions[robot] = row
    return {"full": full, "exclude_one": exclusions, "transitions_by_robot": per_robot,
            "most_changes": {"robots": sorted(k for k, v in per_robot.items() if peak and v["changed"] == peak),
                             "rows_each": peak, "share_each": peak / changed if changed else None}}
