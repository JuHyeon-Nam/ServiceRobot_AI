"""Synthetic score contracts, not measurements on robot data."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import diagnosis_score_ranks as ranks

NAMES = ["A", "정상", "B"]


def fixture():
    y = np.array([0, 0, 0, 2, 0, 2, 0, 1, 1, 1, 1])
    robots = np.array(list("aaaaaaabbbb"))
    # New misses: correct -> sole second, other -> tied second, other ->
    # behind a different fault, correct -> tie for first won by normal.
    b = np.eye(3)[[0, 2, 2, 2, 1, 1, 2, 0, 0, 1, 1]]
    c = np.array([[.25, .625, .125], [.25, .5, .25], [.125, .625, .25], [0, .5, .5],
                  [.5, .5, 0], [.25, .625, .125], [.5, .25, .25],
                  [0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 1, 0]])
    old = {"a": [[0, 0, 1, 1], [0, 1, 0, 1], [0, 2, 0, 1], [0, 2, 1, 2],
                 [2, 1, 1, 1], [2, 2, 1, 1]],
           "b": [[1, 0, 1, 1], [1, 0, 2, 1], [1, 1, 0, 1], [1, 1, 1, 1]]}
    return y, robots, dict(zip(ranks.MODES, (b, c))), old


def test_all_states_and_tie_rules():
    y, robots, s, recorded = fixture()
    out = ranks.summarize(y, robots, s, NAMES, recorded)
    assert {k: [c["axes"] for c in v] for k, v in out["by_robot"].items()} == recorded
    states = out["transitions"]
    assert {k: v["windows"] for k, v in states.items()} == {
        "new_miss": 4, "resolved_miss": 1, "both_detected": 1, "both_missed": 1,
        "new_alarm": 1, "resolved_alarm": 1, "both_normal": 1, "both_alarmed": 1}
    new = states["new_miss"]["leaves31"]
    assert new["sole"] == [0, 1, 1] and new["tied"] == [1, 1, 0]
    assert new["gap"] == [0, 0, 0, 0, 1, 0, 0, 3, 0]
    assert new["leading_fault"] == [1, 0, 2, 1]
    assert new["sole_second_rate"] == 0.25
    assert new["true_sole_second"] == new["true_shared_second"] == new["normal_top_tie"] == new["behind_other_fault"] == 1
    assert states["resolved_miss"]["leaves31"]["gap"][4] == 1
    assert states["resolved_miss"]["leaves31"]["misses"] == 0
    assert states["both_missed"]["leaves31"]["behind_other_fault"] == 1
    assert states["both_normal"]["control"]["sole_second_rate"] is None


@pytest.mark.parametrize("seed", [0, 4, 11])
def test_shuffle_and_missing_transitions(seed):
    y, robots, s, old = fixture()
    ids = np.random.default_rng(seed).permutation(len(y))
    result = ranks.summarize(y[ids], robots[ids], {k: v[ids] for k, v in s.items()}, NAMES, old)
    assert result == ranks.summarize(y, robots, s, NAMES, old)
    empty = ranks.summarize(y[7:], robots[7:], {k: v[7:] for k, v in s.items()}, NAMES, {"b": old["b"]})
    miss = empty["transitions"]["new_miss"]
    assert not miss["windows"] and miss["leaves31"]["sole_second_rate"] is None
    assert miss["leaves31"]["gap"] == [0] * 9


def test_gap_bounds_without_rounding():
    cuts = np.array([0, .01, .01000001, .1, .10000001, .5, .50000001, 1])
    # Exercise binning directly: the values supplied to the reducer are never rounded.
    for sign in (1, -1):
        matrices = np.column_stack([np.zeros_like(cuts), cuts])
        if sign < 0:
            matrices = matrices[:, ::-1]
        y = np.zeros(len(cuts), dtype=int)
        cols = ranks._columns(matrices, y, 1)
        ranks._check_sorted(matrices, y, 1, cols)
        np.testing.assert_array_equal(cols[-1], 4 + sign * np.array([0, 1, 2, 2, 3, 3, 4, 4]))


@pytest.mark.parametrize("normal", [0, 4, 8])
def test_nine_way_competition_ranks(normal):
    rng = np.random.default_rng(206)
    scores = rng.integers(1, 6, (500, 9)).astype(float)
    scores /= scores.sum(axis=1, keepdims=True)
    y = rng.integers(0, 9, len(scores))
    cols = ranks._columns(scores, y, normal)
    ranks._check_sorted(scores, y, normal, cols)
    for i, row in enumerate(scores.tolist()):
        assert cols[0][i] == row.index(max(row))
        assert cols[1][i] == sorted(row, reverse=True).index(row[y[i]])
        assert cols[2][i] == (row.count(row[y[i]]) > 1)
    cols[1][0] += 1
    with pytest.raises(ValueError, match="cross-check"):
        ranks._check_sorted(scores, y, normal, cols)


@pytest.mark.parametrize("case", ["nan", "infinite", "negative", "sum", "dtype", "axes", "labels", "shape",
                                  "duplicate", "normal", "roster", "swapped", "pair"])
def test_refuse_invalid_inputs(case):
    y, robots, s, old = fixture()
    c, names = s["leaves31"], list(NAMES)
    if case in ("nan", "infinite", "negative", "sum"):
        c[1, 1] = {"nan": np.nan, "infinite": np.inf, "negative": -.01, "sum": .6}[case]
    elif case == "dtype":
        s["control"] = s["control"].astype(int)
    elif case == "axes":
        s["other"] = s.pop("control")
    elif case == "labels":
        y[0] = -1
    elif case == "shape":
        s["control"] = s["control"][:-1]
    elif case == "duplicate":
        names[0] = names[1]
    elif case == "normal":
        names[1] = "B2"
    elif case == "roster":
        del old["a"]
    elif case == "swapped":
        s = dict(zip(ranks.MODES, reversed(list(s.values()))))
    else:
        old["a"][0][-1] += 1
    with pytest.raises(ValueError):
        ranks.summarize(y, robots, s, names, old)
