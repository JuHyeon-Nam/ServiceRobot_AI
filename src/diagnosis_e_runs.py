"""Concentration of E-INF-E decisions in contiguous true-label runs."""
from collections import Counter

import numpy as np

from diagnosis_fit_runs import MAX_GAP_NS, fit_run_layout

TARGET, ALTERNATIVE, NORMAL = ACTUAL = ("E-INF-E", "E-INF-A", "정상")
RULE = {
    "actual": list(ACTUAL), "max_gap_ns": MAX_GAP_NS,
    "layout": "all_holdout_rows_before_actual_filter",
    "prediction_bins": [TARGET, NORMAL, "other_fault"],
    "histogram": "nine_counts_control_rows_child20_columns_row_major_then_multiplicity",
    "top3_share": "three_largest_direction_counts_divided_by_all_windows_in_same_direction",
    "undefined_share": None, "runs_can_overlap_across_directions": True,
}


def _counts(values):
    total = int(values.sum())
    largest = sorted(values[values > 0].tolist(), reverse=True)[:3]
    return {"windows": total, "runs": int(np.count_nonzero(values)), "top3_counts": largest,
            "top3_share": sum(largest) / total if total else None}


def _summary(matrices):
    # Each run contributes one matrix. A run can contain changes in both directions.
    lost = matrices[:, 0, 1:].sum(axis=1)
    gained = matrices[:, 1:, 0].sum(axis=1)
    return {"runs": len(matrices), "windows": int(matrices.sum()),
            "control_only": _counts(lost), "child20_only": _counts(gained),
            "both": _counts(matrices[:, 0, 0]),
            "neither": _counts(matrices[:, 1:, 1:].sum(axis=(1, 2))),
            "bidirectional_runs": int(np.count_nonzero((lost > 0) & (gained > 0))),
            "change_runs": int(np.count_nonzero(lost + gained)),
            "prediction_pairs": matrices.sum(axis=0).tolist()}


def summarize(labels, groups, times, control, child20, names):
    """Return aggregate counts only; no timestamps, row indices or run order."""
    if len(set(names)) != len(names) or not set(ACTUAL).issubset(names):
        raise ValueError("expected unique class names including E, A and normal")
    y, groups = np.asarray(labels), np.asarray(groups)
    order, starts, lengths = fit_run_layout(y, groups, times, len(names))
    types = np.full(len(names), 2, dtype=int)
    types[names.index(TARGET)] = 0
    types[names.index(NORMAL)] = 1

    def bins(values):
        pred = np.asarray(values)
        if (pred.shape != y.shape or pred.dtype.kind not in "iu"
                or pred.min() < 0 or pred.max() >= len(names)):
            raise ValueError("invalid prediction vector")
        return types[pred]

    pairs = (3 * bins(control) + bins(child20))[order]
    counts = np.stack([np.add.reduceat(pairs == cell, starts, dtype=np.int64)
                       for cell in range(9)], axis=1).reshape(-1, 3, 3)
    if not np.array_equal(counts.sum(axis=(1, 2)), lengths):
        raise ValueError("run lengths differ")
    actual, robots = y[order[starts]], groups[order[starts]].astype(str)
    result = {"holdout_windows": len(y), "holdout_runs": len(lengths), "by_actual": {}}
    for name in ACTUAL:
        mask = actual == names.index(name)
        entries = {}
        for robot in np.unique(robots[mask]):
            matrices = counts[mask & (robots == robot)]
            hist = Counter(tuple(row) for row in matrices.reshape(-1, 9).tolist())
            entries[str(robot)] = {**_summary(matrices),
                                   "histogram": [[*row, n] for row, n in sorted(hist.items())]}
        result["by_actual"][name] = {**_summary(counts[mask]), "by_robot": entries}
    return result
