"""Within-robot ranking of E-INF-E scores, without fitting or choosing thresholds."""
from itertools import groupby

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from diagnosis_e_runs import ALTERNATIVE, NORMAL, TARGET

NEGATIVES = ("rest", NORMAL, ALTERNATIVE)
COLUMNS = ["robot", "mode", "repeat", "positive", "rest_above", "rest_tied",
           "normal_above", "normal_tied", "a_above", "a_tied"]
RULE = {
    "positive": TARGET, "negatives": list(NEGATIVES), "score": "unchanged_multiclass_E_column",
    "scope": "each_held_robot_with_true_E_separately", "unit": "window",
    "runs": "unchanged_true_label_runs_before_filtering",
    "ap": "sum(positive_count * precision_at_end_of_whole_tie_block) / positives",
    "roc_auc": "(wins + ties / 2) / (positives * negatives)",
    "tie_rate": "ties / (positives * negatives)", "atol": 1e-12,
    "empty_side_metrics": None, "evidence": "descending_positive_score_blocks_exact_ties",
    "columns": COLUMNS, "repeat": "consecutive_blocks_with_identical_counts_not_one_tie",
}


def _measure(positive, negative, levels, counts):
    p, n = len(positive), len(negative)
    result = {"positive_windows": p, "negative_windows": n,
              "positive_fraction": p / (p + n) if p + n else None,
              "average_precision": None, "roc_auc": None, "tie_rate": None,
              "wins": 0, "ties": 0, "losses": 0}
    # Only blocks containing positives contribute to AP. Include all negatives
    # tied at the block's score in precision, independent of input row order.
    ordered = np.sort(negative)
    below = ordered.searchsorted(levels, side="left")
    equal = ordered.searchsorted(levels, side="right") - below
    above = n - below - equal
    if p and n:
        cumulative = np.cumsum(counts, dtype=np.int64)
        ap = float(np.sum(counts * (cumulative / (cumulative + above + equal))) / p)
        wins, ties, losses = (int(counts @ values) for values in (below, equal, above))
        auc = (wins + ties / 2) / (p * n)
        scores = np.concatenate((positive, negative))
        truth = np.arange(p + n) < p
        # Average ranks count cross-label ties as half a win. The excess
        # rank span over positives alone counts just the cross-label ties.
        rank_sum = rankdata(scores)[:p].sum()
        span = rankdata(scores, method="max")[:p] - rankdata(scores, method="min")[:p]
        tied_pairs = int(span.sum() - counts @ (counts - 1))
        if (wins + ties + losses != p * n or ties != tied_pairs
                or rank_sum * 2 - p * (p + 1) != 2 * wins + ties
                or not np.isclose(ap, average_precision_score(truth, scores), rtol=0, atol=RULE["atol"])
                or not np.isclose(auc, roc_auc_score(truth, scores), rtol=0, atol=RULE["atol"])):
            raise ValueError("ranking cross-check failed")
        result.update(average_precision=ap, roc_auc=auc, tie_rate=ties / (p * n),
                      wins=wins, ties=ties, losses=losses)
    return result, above, equal


def robot_ranking(labels, scores, names):
    """One robot and one model. Keep counts for reconstruction, never score values."""
    y, scores = np.asarray(labels), np.asarray(scores)
    if len(set(names)) != len(names) or not {TARGET, NORMAL, ALTERNATIVE}.issubset(names):
        raise ValueError("invalid class order")
    if (y.ndim != 1 or not y.size or y.dtype.kind not in "iu" or y.min() < 0 or y.max() >= len(names)
            or scores.shape != y.shape or scores.dtype.kind != "f" or not np.isfinite(scores).all()
            or scores.min() < 0 or scores.max() > 1):
        raise ValueError("expected aligned labels and finite E scores in [0, 1]")
    is_e = y == names.index(TARGET)
    positive = scores[is_e]
    levels, counts = np.unique(positive, return_counts=True)
    levels, counts = levels[::-1], counts[::-1].astype(np.int64)
    columns = [counts]
    metrics = {}
    for key in NEGATIVES:
        mask = ~is_e if key == "rest" else y == names.index(key)
        metrics[key], above, equal = _measure(positive, scores[mask], levels, counts)
        columns.extend((above, equal))
    # A sequence of different positive scores may have identical counts.
    # Preserve the number of AP steps even when compressing such a sequence.
    blocks = [[sum(1 for _ in group), *row] for row, group in groupby(np.column_stack(columns).tolist())]
    return metrics, blocks
