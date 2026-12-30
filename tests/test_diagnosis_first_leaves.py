"""Synthetic leaf contracts and native LightGBM parity; no performance estimates."""
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from diagnosis_first_leaves import FirstRound, _leaf_table, summarize_leaves


def tree():
    return {"num_leaves": 2, "tree_structure": {
        "split_index": 0,
        "left_child": {"leaf_index": 1, "leaf_value": -1., "leaf_count": 2},
        "right_child": {"leaf_index": 0, "leaf_value": 2., "leaf_count": 1}}}


def test_indices_not_traversal_or_leaf_weight():
    t = tree()
    t["tree_structure"]["right_child"]["leaf_weight"] = 123.4
    v, n = _leaf_table(t)
    assert v.tolist() == [2, -1] and n.tolist() == [1, 2]
    assert _leaf_table({"num_leaves": 1, "tree_structure": {"leaf_count": 3, "leaf_value": 0}})[1][0] == 3


@pytest.mark.parametrize("key,value", [("leaf_index", 0), ("leaf_index", -1), ("leaf_index", 2),
                                       ("leaf_index", True), ("leaf_value", np.nan), ("leaf_count", 0)])
def test_malformed_leaf(key, value):
    t = tree()
    t["tree_structure"]["left_child"][key] = value
    with pytest.raises(ValueError):
        _leaf_table(t)


def native():
    x = np.random.default_rng(101).normal(size=(180, 6))
    y = np.arange(len(x)) % 3
    model = lgb.LGBMClassifier(n_estimators=3, random_state=42, n_jobs=2, verbosity=-1).fit(x, y)
    return model.booster_, x


def test_check_only_fit_counts_across_batches():
    model, x = native()
    first = FirstRound(model, 3, 2)
    first.replay(x[:20], fit=False)
    first.replay(x[:41], fit=True)
    with pytest.raises(ValueError, match="visits"):
        first.verify_fit()
    first.replay(x[41:], fit=True)
    first.verify_fit()
    with pytest.raises(ValueError, match="layout"):
        FirstRound(model, 2, 2)


@pytest.mark.parametrize("corruption", ["raw", "score", "leaf", "width"])
def test_mismatched_output(monkeypatch, corruption):
    model, x = native()
    first = FirstRound(model, 3, 2)
    predict = model.predict

    def altered(x, **opts):
        v = predict(x, **opts)
        if opts.get("pred_leaf"):
            if corruption == "leaf":
                v[0, 0] = -1
            if corruption == "width":
                return v[:, :1]
        elif opts.get("raw_score"):
            if corruption == "raw":
                v[0, 0] += 1
        elif corruption == "score":
            v[0] = [1., 0., 0.]
        return v

    monkeypatch.setattr(model, "predict", altered)
    with pytest.raises(ValueError):
        first.replay(x, fit=True)


def summarize(**kwargs):
    args = dict(fit_ids=[2, 0, 0, 2, 1], labels=[1, 0, 0, 1, 0], robots=["a", "a", "b", "a", "b"],
                weights=[3., 1., 1., 3., 1.], held_target_ids=[0, 0])
    return summarize_leaves(**{k: np.asarray(v) for k, v in {**args, **kwargs}.items()}, target=1, classes=3)


def test_held_only_target_does_not_affect_fit_support():
    a, b = summarize()
    assert a == {"leaf_index": 0, "fit_rows": 2, "fit_robots": 2, "fit_class_counts": [2, 0, 0],
                 "fit_class_weight_sums": [2., 0., 0.], "fit_weight_sum": 2., "fit_target_robots": 0,
                 "holdout_target_rows": 2}
    assert b["leaf_index"] == 2 and b["fit_robots"] == b["fit_target_robots"] == 1
    assert b["holdout_target_rows"] == 0 and b["fit_weight_sum"] == 6.
    assert summarize(held_target_ids=[2]) == [{**b, "holdout_target_rows": 1}]


@pytest.mark.parametrize("args", [{"fit_ids": [1]}, {"weights": [1, 1, 2, np.inf, 1]}, {"robots": ["a"]},
                                  {"weights": np.zeros(5)}, {"held_target_ids": [5]}, {"labels": np.ones(5)}])
def test_reject_invalid_rows(args):
    with pytest.raises(ValueError):
        summarize(**args)
