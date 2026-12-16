"""Offline within-class robot weighting. No holdout rows or serving features."""
from __future__ import annotations

import numpy as np

from diagnosis_evaluation import class_weights

BASE = "sqrt_balanced"
ADJUSTED = "within_class_robot_sqrt"
LIMITS = (0.5, 2.0)


def policy_specs():
    return {
        BASE: {"source": "fit_labels", "mode": BASE},
        ADJUSTED: {"source": "fit_labels_and_robot_ids", "base": BASE,
                   "factor": "sqrt(class_rows / (class_robots * robot_class_rows))",
                   "clip_before_normalization": list(LIMITS),
                   "normalization": "divide_by_class_row_mean_of_clipped_factor",
                   "include_normal": True, "inference_transform": None},
    }


def fit_robot_weights(labels, groups, names):
    """Return two aligned vectors and their per-class fit contributions, not feature importance."""
    y, robots = np.asarray(labels), np.asarray(groups)
    if (y.ndim != 1 or not y.size or y.dtype.kind not in "iu" or len(names) < 2
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names) or "정상" not in names
            or not np.array_equal(np.unique(y), np.arange(len(names)))):
        raise ValueError("expected complete integer fit labels in class order")
    if (robots.shape != y.shape or robots.dtype.kind != "U"
            or any(not x or x != x.strip() or x.lower() in {"none", "null", "nan", "nat"}
                   for x in np.unique(robots))):
        raise ValueError("expected aligned, nonempty fit robot IDs")

    base = class_weights(y, BASE)
    adjusted = base.copy()
    audit = {}
    for i, name in enumerate(names):
        ids = np.flatnonzero(y == i)
        keys, inverse, counts = np.unique(robots[ids], return_inverse=True, return_counts=True)
        n, g = len(ids), len(keys)
        clipped = np.clip(np.sqrt(n / (g * counts)), *LIMITS)
        factors = clipped / (np.dot(counts, clipped) / n)
        adjusted[ids] *= factors[inverse]
        # The base policy assigns the same per-row weight to all observations of a class.
        before = counts * base[ids[0]]
        after = before * factors
        total = base[ids].sum()
        new_total = adjusted[ids].sum()
        if (not np.isfinite(total) or not np.isfinite(new_total) or np.any(adjusted[ids] <= 0)
                or not np.isclose(total, new_total, rtol=1e-12, atol=0)):
            raise ValueError("invalid or nonconserving fit weights")
        audit[name] = {
            "rows": n, "robots": g, "weight_before": float(total), "weight_after": float(new_total),
            "max_share_before": float(counts.max() / n), "max_share_after": float(after.max() / after.sum()),
            "per_robot": {str(key): {
                "rows": int(counts[k]), "clipped_factor": float(clipped[k]), "multiplier": float(factors[k]),
                "weight_before": float(before[k]), "weight_after": float(after[k]),
                "share_before": float(counts[k] / n), "share_after": float(after[k] / after.sum()),
            } for k, key in enumerate(keys)},
        }
    return {BASE: base, ADJUSTED: adjusted}, audit
