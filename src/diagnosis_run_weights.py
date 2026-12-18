"""Fit-only correction for concentrated sequences of retained target windows."""
import numpy as np

from diagnosis_evaluation import class_weights
from diagnosis_fit_runs import fit_run_layout
from diagnosis_robot_weights import BASE

ADJUSTED = "within_cell_run_sqrt"
POLICY = {"base": BASE, "source": "fit_labels_robot_ids_and_target_times",
          "raw": "(1 + 1/sqrt(run_length_in_windows)) / 2",
          "normalization": "divide_by_row_mean_within_robot_and_label",
          "include_normal": True, "inference_transform": None,
          "top3": "same_three_longest_runs_before_and_after_ties_in_robot_time_order"}


def _contribution(ids, lengths, factors, weight):
    sizes = lengths[ids]
    before = sizes * weight
    after = before * factors[ids]
    if (not np.isfinite(after).all() or np.any(after <= 0)
            or not np.isclose(before.sum(), after.sum(), rtol=1e-12, atol=0)):
        raise ValueError("invalid or nonconserving weight mass")
    top = np.argsort(-sizes, kind="stable")[:3]
    return {"rows": int(sizes.sum()), "runs": len(ids),
            "min_multiplier": float(factors[ids].min()), "max_multiplier": float(factors[ids].max()),
            "weight_before": float(before.sum()), "weight_after": float(after.sum()),
            "top3_rows": int(sizes[top].sum()), "top3_share_before": float(before[top].sum() / before.sum()),
            "top3_share_after": float(after[top].sum() / after.sum())}


def fit_run_weights(labels, groups, target_times, names):
    """Return both vectors in input row order and the audited, nonempty cell distributions."""
    y = np.asarray(labels)
    if (len(names) < 2 or any(not isinstance(k, str) or not k.strip() for k in names)
            or len(names) != len(set(names)) or "정상" not in names):
        raise ValueError("expected unique class names including normal")
    order, starts, lengths = fit_run_layout(y, groups, target_times, len(names))
    first = order[starts]
    robots, classes = np.asarray(groups).astype(str, copy=False)[first], y[first]
    if not np.array_equal(np.unique(classes), np.arange(len(names))):
        raise ValueError("incomplete fit class coverage")
    base = class_weights(y, BASE)
    factors = np.ones(len(lengths), dtype=np.float64)
    table = {}
    for i, name in enumerate(names):
        runs = np.flatnonzero(classes == i)
        weight = base[first[runs[0]]]
        cells = {}
        for robot in np.unique(robots[runs]):
            ids = runs[robots[runs] == robot]
            sizes, inverse, counts = np.unique(lengths[ids], return_inverse=True, return_counts=True)
            if len(sizes) > 1:
                raw = (1 + 1 / np.sqrt(sizes)) / 2
                # A run of length L contributes L observations to the denominator.
                mean = np.average(raw, weights=sizes * counts)
                factors[ids] = raw[inverse] / mean
            cells[str(robot)] = {**_contribution(ids, lengths, factors, weight),
                                 "length_counts": {str(n): int(k) for n, k in zip(sizes, counts)}}
        table[name] = {**_contribution(runs, lengths, factors, weight), "per_robot": cells}
    if np.any((factors < 0.5) | (factors > 2)):
        raise ValueError("run multipliers out of bounds")
    adjusted = base.copy()
    adjusted[order] *= np.repeat(factors, lengths)
    if not np.isfinite(adjusted).all() or (adjusted <= 0).any():
        raise ValueError("invalid sample weights")
    return {BASE: base, ADJUSTED: adjusted}, table
