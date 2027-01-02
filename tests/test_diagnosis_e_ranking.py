"""Synthetic checks for ranking direction, support, ties and lossless count compression."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import diagnosis_e_ranking as rank

NAMES = ["other", rank.ALTERNATIVE, rank.TARGET, rank.NORMAL]


def test_ties_count_once_at_the_end_of_a_score_group():
    labels = np.array([0, 2, 2, 3, 1, 2, 3])
    scores = np.array([.9, .7, .7, .7, .5, .4, .1])
    metrics, blocks = rank.robot_ranking(labels, scores, NAMES)
    assert blocks == [[1, 2, 1, 1, 0, 1, 0, 0], [1, 1, 3, 0, 1, 0, 1, 0]]
    m = metrics["rest"]
    assert m["positive_fraction"] == 3 / 7
    assert (m["wins"], m["ties"], m["losses"]) == (5, 2, 5)
    assert m["average_precision"] == pytest.approx((2 * 2 / 4 + 3 / 6) / 3)
    assert m["roc_auc"] == 0.5 and m["tie_rate"] == 2 / 12
    assert metrics[rank.NORMAL]["roc_auc"] == 4 / 6
    assert metrics[rank.ALTERNATIVE]["roc_auc"] == 2 / 3
    assert rank.robot_ranking(labels[::-1], scores[::-1], NAMES) == (metrics, blocks)


def test_positive_only_steps_do_not_merge_into_a_single_tie():
    metrics, blocks = rank.robot_ranking([2, 2, 3], [.5, np.nextafter(.5, 1.), .8], NAMES)
    assert blocks == [[2, 1, 1, 0, 1, 0, 0, 0]]
    assert metrics["rest"]["average_precision"] == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert metrics["rest"]["roc_auc"] == 0
    tied, _ = rank.robot_ranking([2, 2, 3], [.5, .5, .8], NAMES)
    assert tied["rest"]["average_precision"] == pytest.approx(2 / 3)


def test_constant_scores_and_adjacent_floats():
    tied, _ = rank.robot_ranking([2, 2, 0, 1, 3], [.1] * 5, NAMES)
    for m in tied.values():
        assert m["tie_rate"] == 1 and m["roc_auc"] == .5
        assert m["average_precision"] == pytest.approx(m["positive_fraction"])
    exact, _ = rank.robot_ranking([2, 3], [np.nextafter(.5, 1.), .5], NAMES)
    assert exact["rest"]["roc_auc"] == exact["rest"]["average_precision"] == 1
    assert exact["rest"]["ties"] == 0


@pytest.mark.parametrize("label", [0, 1, 2, 3])
def test_missing_side_is_not_a_zero_score(label):
    metrics, blocks = rank.robot_ranking([label], [.3], NAMES)
    assert bool(blocks) == (label == 2)
    for m in metrics.values():
        assert all(m[k] is None for k in ("average_precision", "roc_auc", "tie_rate"))
        if m["negative_windows"] + m["positive_windows"] == 0:
            assert m["positive_fraction"] is None
        else:
            assert m["positive_fraction"] == float(label == 2)


@pytest.mark.parametrize("labels,scores", [
    ([], []), ([1.5], [.1]), ([-1], [.2]), ([4], [.5]), ([True], [.5]),
    ([2], [.1, .2]), ([2], [[.1]]), ([2], [1]), ([3], [1.1]),
    ([2], [-.1]), ([2], [np.inf]), ([2], [np.nan])])
def test_invalid_input(labels, scores):
    with pytest.raises(ValueError):
        rank.robot_ranking(labels, scores, NAMES)


@pytest.mark.parametrize("names", [NAMES + [rank.TARGET], NAMES[2:], ["a", "b"]])
def test_invalid_axes(names):
    with pytest.raises(ValueError, match="class order"):
        rank.robot_ranking([1], [.1], names)


@pytest.mark.parametrize("func", ["average_precision_score", "roc_auc_score"])
def test_reference_mismatch_is_fatal(monkeypatch, func):
    monkeypatch.setattr(rank, func, lambda *_: 0.)
    with pytest.raises(ValueError, match="cross-check"):
        rank.robot_ranking([2, 3], [.9, .1], NAMES)


def test_counts_exceed_signed_int32():
    n = 47000
    m, _ = rank.robot_ranking(np.repeat([2, 3], n), np.ones(2 * n), NAMES)
    assert m["rest"]["ties"] == n * n
    assert m["rest"]["roc_auc"] == .5
