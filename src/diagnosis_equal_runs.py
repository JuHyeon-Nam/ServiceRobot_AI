"""Equal mass per retained run within each fit robot and true class."""
import numpy as np

from benchmark_centered import array_hash, spec_hash
from diagnosis_evaluation import class_weights
from diagnosis_fit_runs import MAX_GAP_NS, fit_run_layout

CONTROL, CANDIDATE = "control", "equal_runs"
MODES = (CONTROL, CANDIDATE)
POLICY = {"base": "sqrt_balanced", "multiplier": "cell_rows/(cell_runs*run_length)",
          "cell": ["fit_robot", "true_class"], "include_normal": True, "max_gap_ns": MAX_GAP_NS,
          "multiplier_clipped": False, "inference_transform": None}


def _summary(before, after, sizes, factors):
    singleton = sizes == 1
    if not np.isclose(before.sum(), after.sum(), rtol=1e-12, atol=0):
        raise ValueError("weight mass changed")
    result = {"rows": int(sizes.sum()), "runs": len(sizes), "singleton_runs": int(singleton.sum()),
              "min_multiplier": float(factors.min()), "max_multiplier": float(factors.max())}
    for mode, mass in zip(MODES, (before, after), strict=True):
        result[mode] = {"total": float(mass.sum()),
                        "max_window_share": float((mass / sizes).max() / mass.sum()),
                        "singleton_share": float(mass[singleton].sum() / mass.sum())}
    return result


def equal_run_weights(labels, robots, times, names, base, fit):
    """Return weights in original fit row order plus the checksums of the time layout."""
    if (len(set(names)) != len(names) or "정상" not in names or len(fit) != len(labels)
            or np.any(fit[1:] <= fit[:-1])):
        raise ValueError("invalid class names or fit row order")
    order, starts, lengths = fit_run_layout(labels, robots, times, len(names))
    if (not np.array_equal(np.unique(labels), np.arange(len(names)))
            or not np.array_equal(base, class_weights(labels, POLICY["base"]))):
        raise ValueError("incomplete classes or wrong base weights")
    first = order[starts]
    groups, classes = robots[first], labels[first]
    factors = np.empty(len(first), dtype=np.float64)
    cells = {}
    layout = []
    for i, name in enumerate(names):
        for robot in np.unique(groups[classes == i]):
            ids = np.flatnonzero((groups == robot) & (classes == i))
            sizes = lengths[ids]
            factors[ids] = sizes.sum() / (len(ids) * sizes)
            cells[(str(robot), name)] = ids
            layout.append([str(robot), name, sizes.tolist()])

    # Verify the actual row vector, not only the theoretical run multipliers.
    adjusted = base.copy()
    adjusted[order] *= np.repeat(factors, lengths)
    if not np.isfinite(adjusted).all() or np.any(adjusted <= 0):
        raise ValueError("invalid adjusted weights")
    before = np.add.reduceat(base[order], starts)
    after = np.add.reduceat(adjusted[order], starts)

    def summarize(ids):
        return _summary(before[ids], after[ids], lengths[ids], factors[ids])

    by_class = {name: {**summarize(classes == i), "per_robot": {}} for i, name in enumerate(names)}
    for (robot, name), ids in cells.items():
        if not np.allclose(after[ids], before[ids].sum() / len(ids), rtol=1e-12, atol=0):
            raise ValueError("run totals differ within a cell")
        if np.ptp(lengths[ids]) == 0 and not np.all(factors[ids] == 1):
            raise ValueError("equal-length runs must not change")
        sizes, counts = np.unique(lengths[ids], return_counts=True)
        by_class[name]["per_robot"][robot] = {
            **summarize(ids), "length_counts": {str(s): int(n) for s, n in zip(sizes, counts, strict=True)}}
    audit = {"overall": summarize(slice(None)), "by_class": by_class, "fit_cells": len(cells),
             "fit_runs": len(lengths), "ordered_index_sha256": array_hash(fit[order]),
             "lengths_sha256": spec_hash(sorted(layout))}
    return adjusted, audit
