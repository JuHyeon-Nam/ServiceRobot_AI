"""Round-by-round diagnostics on a fixed, final-prediction-selected cohort."""
from collections import Counter

import numpy as np

TARGET = "E-RBT-N"
EDGES = (0.05, 0.25, 0.5)
RULE = {
    "target": TARGET,
    "population": "actual_target_or_either_final_prediction_target",
    "intermediate_false_positives": "within_final_cohort_only",
    "rounds": "one_based_inclusive_prefix",
    "raw_crosscheck": "sum_single_iteration_logits_then_softmax",
    "atol": 1e-12,
    "ties": "exact_equality_first_max_in_class_order",
    "rank": "one_plus_strictly_higher_than_truth",
    "rival": "highest_scoring_non_truth",
    "gap": "native_truth_minus_rival_signed_bin_zero_for_tie",
    "absolute_gap_upper_inclusive": [*EDGES, 1.0],
    "span": ["first_round", "last_round", "histogram"],
    "columns": ["actual", "predicted", "true_rank", "true_tied", "rival", "rival_tied",
                "gap_bin", "previous_prediction_or_minus_one", "windows"],
}


def check_scores(scores, rows, classes):
    a = np.asarray(scores)
    if (a.shape != (rows, classes) or a.dtype.kind != "f" or not np.isfinite(a).all()
            or np.any(a < 0) or np.any(a > 1) or not np.allclose(a.sum(1), 1, atol=1e-10, rtol=0)):
        raise ValueError("invalid multiclass scores")
    return a


def prefixes(model, frame, rounds, classes, threads):
    """Compare each native prefix to an independent sum, not differences of prefixes."""
    total = np.zeros((len(frame), classes), dtype=np.float64)
    for i in range(rounds):
        delta = model.predict(frame, start_iteration=i, num_iteration=1, raw_score=True, num_threads=threads)
        if delta.shape != total.shape or not np.isfinite(delta).all():
            raise ValueError("invalid single-round raw scores")
        total += delta
        direct = model.predict(frame, start_iteration=0, num_iteration=i + 1, num_threads=threads)
        scores = check_scores(direct, len(frame), classes)
        exp = np.exp(total - total.max(axis=1, keepdims=True))
        rebuilt = exp / exp.sum(1, keepdims=True)
        if (not np.allclose(scores, rebuilt, rtol=0, atol=RULE["atol"])
                or not np.array_equal(scores.argmax(1), rebuilt.argmax(1))):
            raise ValueError(f"prefix and raw sum disagree at round {i + 1}")
        yield scores


def _cells(y, scores, previous):
    rows = np.arange(len(y))
    truth = scores[rows, y]
    alternatives = scores.copy()
    alternatives[rows, y] = -np.inf
    rival = alternatives.argmax(1)
    best = alternatives[rows, rival]
    rank = 1 + (scores > truth[:, None]).sum(1)
    tied = (scores == truth[:, None]).sum(1) > 1
    rival_tied = (alternatives == best[:, None]).sum(1) > 1
    gap = truth - best
    bins = np.sign(gap) * (1 + np.searchsorted(EDGES, np.abs(gap)))
    return np.column_stack((y, scores.argmax(1), rank, tied, rival, rival_tied, bins, previous)).astype(np.int64)


def trajectory(model, frame, y, robots, final, *, rounds, classes, threads):
    y, robots, final = map(np.asarray, (y, robots, final))
    if (not len(frame) or y.shape != (len(frame),) or robots.shape != y.shape or final.shape != y.shape
            or rounds < 1 or classes < 2 or threads < 1
            or any(a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= classes for a in (y, final))):
        raise ValueError("invalid cohort")
    masks = {robot: robots == robot for robot in np.unique(robots).tolist()}
    spans = {robot: [] for robot in masks}
    previous = np.full(len(y), -1, dtype=np.int64)
    for t, scores in enumerate(prefixes(model, frame, rounds, classes, threads), 1):
        cells = _cells(y, scores, previous)
        previous = cells[:, 1]
        for robot, mask in masks.items():
            counts = Counter(map(tuple, cells[mask].tolist()))
            hist = [[*k, n] for k, n in sorted(counts.items())]
            history = spans[robot]
            if history and history[-1][2] == hist:
                history[-1][1] = t
            else:
                history.append([t, t, hist])
    if not np.array_equal(previous, final):
        raise ValueError("cohort prediction differs from full replay")
    return spans
