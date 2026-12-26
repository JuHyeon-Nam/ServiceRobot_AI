"""Paired score diagnostics. Publish counts only, including for singleton cells."""
import numpy as np

from audit_run_weight_pairs import paired_counts

MODES = ("control", "leaves31")
FAULT = ("both_detected", "new_miss", "resolved_miss", "both_missed")
HEALTHY = ("both_alarmed", "resolved_alarm", "new_alarm", "both_normal")
CUTS = (0.01, 0.1, 0.5)
RULE = {
    "axes": list(MODES), "score": "native_multiclass_predict_no_rescaling",
    "winner": "first_max_in_class_order", "ties": "exact_equal_score",
    "true_rank": "one_plus_strictly_higher_count_separate_tied_histogram",
    "gap": "normal_minus_max_fault", "absolute_gap_upper_inclusive": [*CUTS, 1.0],
    "gap_bins": ["negative_large_to_small_4_bins", "exact_zero", "positive_small_to_large_4_bins"],
    "leading_fault": "class_index_histogram_with_last_extra_bin_for_ties",
    "runner_up": "true_fault_unique_second_under_unique_normal_first",
    "runner_up_denominator": "all_misses_in_arm_including_winning_ties",
    "undefined_rate": None, "fault_states": list(FAULT), "normal_states": list(HEALTHY),
    "cell_axes": ["actual", *MODES, "windows"],
}


def _columns(scores, y, normal):
    pos = np.arange(len(y))
    true = scores[pos, y, None]
    rank = (scores > true).sum(axis=1)
    tied = (scores == true).sum(axis=1) > 1
    faults = scores.copy()
    faults[:, normal] = -np.inf
    leader = faults.argmax(axis=1)
    best = faults[pos, leader]
    leader[(faults == best[:, None]).sum(axis=1) > 1] = scores.shape[1]
    gap = scores[:, normal] - best
    band = np.searchsorted(CUTS, np.abs(gap), side="left") + 1
    gap_index = 4 + np.sign(gap).astype(int) * band
    return scores.argmax(axis=1), rank, tied, leader, gap_index


def _check_sorted(scores, y, normal, columns):
    """Independently sort every row; first/last positions resolve tied ranks."""
    order = np.argsort(-scores, axis=1, kind="stable")
    ordered = np.take_along_axis(scores, order, axis=1)
    hits = ordered == scores[np.arange(len(y)), y, None]
    first = hits.argmax(axis=1)
    last = scores.shape[1] - 1 - hits[:, ::-1].argmax(axis=1)
    fault_order = order[order != normal].reshape(len(y), -1)
    faults = np.take_along_axis(scores, fault_order, axis=1)
    top = fault_order[:, 0].copy()
    if faults.shape[1] > 1:
        top[faults[:, 0] == faults[:, 1]] = scores.shape[1]
    gap = scores[:, normal] - faults[:, 0]
    band = sum((np.abs(gap) > bound).astype(int) for bound in (0, *CUTS))
    bucket = np.where(gap < 0, 4 - band, 4 + band)
    expected = order[:, 0], first, first != last, top, bucket
    if not all(np.array_equal(a, b) for a, b in zip(columns, expected, strict=True)):
        raise ValueError("stable-sort rank or gap cross-check failed")


def _counts(columns, ids, classes):
    _, rank, tied, leader, gap = (col[ids] for col in columns)
    return {"sole": np.bincount(rank[~tied], minlength=classes).tolist(),
            "tied": np.bincount(rank[tied], minlength=classes).tolist(),
            "leading_fault": np.bincount(leader, minlength=classes + 1).tolist(),
            "gap": np.bincount(gap, minlength=9).tolist()}


def _rollup(cells, normal, classes):
    total = sum(cell["axes"][3] for cell in cells)
    results = {"windows": total}
    for axis, mode in enumerate(MODES, 1):
        def histogram(key, size):
            return [sum(cell[mode][key][i] for cell in cells) for i in range(size)]

        # For actual faults predicted normal, a strict positive gap means normal
        # is the unique winner. Only then is rank two the best fault score.
        misses = [c for c in cells if c["axes"][0] != normal and c["axes"][axis] == normal]
        n = sum(c["axes"][3] for c in misses)
        tie_first = sum(c[mode]["gap"][4] for c in misses)
        sole = sum(c[mode]["sole"][1] for c in misses)
        shared = sum(c[mode]["tied"][1] for c in misses)
        results[mode] = {
            "sole": histogram("sole", classes), "tied": histogram("tied", classes),
            "leading_fault": histogram("leading_fault", classes + 1), "gap": histogram("gap", 9),
            "misses": n, "normal_top_tie": tie_first, "true_sole_second": sole,
            "true_shared_second": shared, "behind_other_fault": n - tie_first - sole - shared,
            "sole_second_rate": sole / n if n else None,
        }
    return results


def summarize(labels, robots, scores, names, recorded):
    """First reproduce all paired predictions, then partition the same windows by transition."""
    y, robots = np.asarray(labels), np.asarray(robots)
    classes = len(names)
    if (classes < 2 or len(set(names)) != classes or "정상" not in names or set(scores) != set(MODES)
            or y.ndim != 1 or not len(y) or y.dtype.kind not in "iu" or y.min() < 0 or y.max() >= classes
            or robots.shape != y.shape or set(np.unique(robots)) != set(recorded)):
        raise ValueError("invalid axes, labels or holdout roster")
    normal = names.index("정상")
    matrices = [np.asarray(scores[mode]) for mode in MODES]
    for s in matrices:
        if (s.shape != (len(y), classes) or s.dtype.kind != "f" or not np.isfinite(s).all()
                or np.any(s < 0) or np.any(s > 1) or not np.allclose(s.sum(axis=1), 1, rtol=0, atol=1e-10)):
            raise ValueError("invalid native multiclass scores")
    before, after = (s.argmax(axis=1) for s in matrices)
    by_robot = {robot: np.flatnonzero(robots == robot) for robot in sorted(recorded)}
    for robot, ids in by_robot.items():
        if paired_counts(y[ids], before[ids], after[ids], classes) != recorded[robot]:
            raise ValueError("paired predictions changed")
    columns = {}
    for mode, s in zip(MODES, matrices, strict=True):
        columns[mode] = _columns(s, y, normal)
        _check_sorted(s, y, normal, columns[mode])

    cells = {robot: [] for robot in by_robot}
    states = {state: [] for state in (*FAULT, *HEALTHY)}
    for robot, ids in by_robot.items():
        truth, old, new = y[ids], before[ids], after[ids]
        for a, b, c, n in recorded[robot]:
            selected = ids[(truth == a) & (old == b) & (new == c)]
            if len(selected) != n:
                raise ValueError("cell membership differs")
            state = (HEALTHY if a == normal else FAULT)[2 * (b == normal) + (c == normal)]
            cell = {"axes": [a, b, c, n], "state": state,
                    **{mode: _counts(columns[mode], selected, classes) for mode in MODES}}
            cells[robot].append(cell)
            states[state].append(cell)
    return {"by_robot": cells, "transitions": {k: _rollup(v, normal, classes) for k, v in states.items()}}
