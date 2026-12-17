"""Temporal concentration of retained fit targets, not physical failure episodes."""
from __future__ import annotations

import re

import numpy as np

from diagnosis_temporal import temporal_inputs

MAX_GAP_NS = 60_000_000_000


def fit_run_layout(labels, groups, target_times, class_count):
    """A permutation of fit rows, start offsets and lengths in that permutation."""
    labels = np.asarray(labels)
    if (type(class_count) is not int or class_count < 1 or labels.ndim != 1 or not labels.size
            or labels.dtype.kind not in "iu" or labels.shape != np.shape(groups)
            or labels.min() < 0 or labels.max() >= class_count):
        raise ValueError("expected aligned in-range integer fit labels")
    times = np.asarray(target_times)
    if times.shape != labels.shape or times.dtype.kind not in "US":
        raise ValueError("expected aligned timestamp strings")
    # ISO parsing can silently truncate a fractional second beyond nanosecond precision.
    too_precise = re.compile(r"[.,]\d{10}")
    if any(too_precise.search(str(t)) for t in times):
        raise ValueError("target time exceeds nanosecond precision")
    robots, stamps = temporal_inputs(groups, times)
    # Never group by class before cutting: A, normal, A must stay three runs.
    order = np.lexsort((stamps, robots))
    robot, label = robots[order], labels[order]
    # Within a sorted robot even a gap across the entire int64 epoch fits uint64.
    # A robot boundary always cuts, irrespective of the wrapped cross-robot delta.
    gaps = np.diff(stamps[order].view(np.uint64))
    cuts = (robot[1:] != robot[:-1]) | (label[1:] != label[:-1]) | (gaps > MAX_GAP_NS)
    starts = np.r_[0, np.flatnonzero(cuts) + 1]
    return order, starts, np.diff(np.r_[starts, len(order)])


def _summary(lengths):
    rows = int(lengths.sum())
    longest = int(lengths.max())
    top_three = int(np.sort(lengths)[-3:].sum())
    return {"rows": rows, "runs": len(lengths), "singletons": int(np.count_nonzero(lengths == 1)),
            "longest_rows": longest, "longest_share": longest / rows,
            "top3_rows": top_three, "top3_share": top_three / rows}


def summarize_fit(labels, groups, target_times, names):
    """Aggregate over whole runs. Only nonempty robot/class cells have histograms."""
    if (not names or any(not isinstance(k, str) or not k.strip() for k in names)
            or len(names) != len(set(names))):
        raise ValueError("expected unique class names")
    order, starts, lengths = fit_run_layout(labels, groups, target_times, len(names))
    first = order[starts]
    robots = np.asarray(groups).astype(str, copy=False)[first]
    classes = np.asarray(labels)[first]
    by_robot = {}
    for robot in np.unique(robots):
        mask = robots == robot
        cells = {}
        for label in np.unique(classes[mask]):
            cell = lengths[mask & (classes == label)]
            sizes, counts = np.unique(cell, return_counts=True)
            cells[names[label]] = {**_summary(cell),
                                   "length_counts": {str(n): int(k) for n, k in zip(sizes, counts)}}
        by_robot[str(robot)] = {**_summary(lengths[mask]), "by_class": cells}
    by_class = {}
    for label in np.unique(classes):
        mask = classes == label
        by_class[names[label]] = {**_summary(lengths[mask]), "robots": len(np.unique(robots[mask]))}
    return {"overall": _summary(lengths), "by_class": by_class, "by_robot": by_robot}
