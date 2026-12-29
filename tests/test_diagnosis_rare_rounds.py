"""Synthetic logits and a tiny native Booster, never a performance benchmark."""
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import diagnosis_rare_rounds as rr


class Model:
    def __init__(self, change=None):
        self.change = change

    def predict(self, x, *, start_iteration, num_iteration, num_threads, raw_score=False):
        assert num_threads == 2
        if raw_score:
            assert num_iteration == 1
            if self.change == "bad_raw":
                return np.full_like(x, np.nan)
            if self.change == "drift" and start_iteration == 1:
                return x
            return x if start_iteration == 0 else np.zeros_like(x)
        assert start_iteration == 0
        values = np.exp(x)
        return values / values.sum(1, keepdims=True)


def trace(model, **kwargs):
    x = np.array([[1., 1., 0.], [1., 1., 0.], [1., 0., 0.]])
    args = dict(frame=x, y=[1, 1, 0], robots=["a", "a", "b"], final=[0, 0, 0], rounds=4, classes=3, threads=2)
    return rr.trajectory(model, **{**args, **kwargs})


def test_equal_top_scores_and_contiguous_span():
    result = trace(Model())
    assert result["a"] == [[1, 1, [[1, 0, 1, 1, 0, 0, 0, -1, 2]]],
                           [2, 4, [[1, 0, 1, 1, 0, 0, 0, 0, 2]]]]
    assert result["b"][0][2] == [[0, 0, 1, 0, 1, 1, 3, -1, 1]]
    assert all(type(n) is int for n in result["a"][0][2][0])


@pytest.mark.parametrize("gap,bucket", [(0, 0), (0.05, 1), (0.051, 2), (0.25, 2), (0.5, 3),
                                        (1, 4), (-0.5, -3), (-0.501, -4)])
def test_signed_bins(gap, bucket):
    scores = np.array([[max(gap, 0), max(-gap, 0)]], dtype=float)
    row = rr._cells(np.array([0]), scores, [-1])[0]
    assert row[6] == bucket and row[2] == 1 + (gap < 0)


@pytest.mark.parametrize("bad", [[[0.4, 0.5]], [[0.5, np.nan]], [[-0.1, 1.1]], [[0, 1]], [[1.]]])
def test_score_contract(bad):
    with pytest.raises(ValueError, match="scores"):
        rr.check_scores(bad, 1, 2)


@pytest.mark.parametrize("change", ["drift", "bad_raw"])
def test_raw_crosscheck(change):
    with pytest.raises(ValueError, match="raw"):
        trace(Model(change))


@pytest.mark.parametrize("kwargs", [{"rounds": 0}, {"classes": 1}, {"y": [-1, 1, 0]}, {"robots": ["a"]},
                                    {"y": [0., 0., 0.]}, {"final": [0, 0, 1]}])
def test_cohort_alignment(kwargs):
    with pytest.raises(ValueError, match="cohort"):
        trace(Model(), **kwargs)


def test_native_iteration_offsets_and_true_ranks():
    rng = np.random.default_rng(64)
    x = rng.normal(size=(300, 5))
    y = np.arange(len(x)) % 3
    model = lgb.LGBMClassifier(n_estimators=6, n_jobs=2, verbosity=-1, random_state=8).fit(x, y).booster_
    final = model.predict(x, num_threads=2).argmax(1)
    spans = rr.trajectory(model, x, y, ["a"] * len(x), final, rounds=6, classes=3, threads=2)["a"]
    for t in range(1, 7):
        scores = model.predict(x, num_iteration=t, num_threads=2)
        hist, = [cells for lo, hi, cells in spans if lo <= t <= hi]
        assert sum(row[-1] for row in hist) == len(x)
        assert sum(row[-1] for row in hist if row[0] == row[1]) == (scores.argmax(1) == y).sum()
        for i in range(3):
            assert sum(row[-1] for row in hist if row[2] == i + 1) == (
                (scores > scores[np.arange(len(x)), y, None]).sum(1) == i).sum()
