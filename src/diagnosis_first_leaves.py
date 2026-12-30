"""Reconstruct a multiclass GBDT's first round from its native leaf indices."""
import math

import numpy as np

from diagnosis_rare_rounds import check_scores


def _leaf_table(tree):
    # Traversal order need not match LightGBM's leaf numbering.
    nodes = [tree["tree_structure"]]
    size = tree["num_leaves"]
    if type(size) is not int or size < 1:
        raise ValueError("invalid leaf count")
    values = np.empty(size)
    counts = np.zeros(size, dtype=np.int64)
    while nodes:
        node = nodes.pop()
        if "split_index" in node:
            nodes.extend((node["left_child"], node["right_child"]))
            continue
        idx = node.get("leaf_index", 0 if size == 1 else None)
        count, value = node["leaf_count"], node["leaf_value"]
        if (type(idx) is not int or not 0 <= idx < size or counts[idx]
                or type(count) is not int or count <= 0 or not math.isfinite(value)):
            raise ValueError("invalid or duplicate leaf")
        values[idx], counts[idx] = value, count
    if not counts.all():
        raise ValueError("incomplete leaf table")
    return values, counts


class FirstRound:
    """Bind one tree per class. Only fit rows contribute to native count checks."""

    def __init__(self, model, classes, threads):
        self.model, self.threads = model, threads
        dump = model.dump_model(start_iteration=0, num_iteration=1)
        trees = dump["tree_info"]
        if (classes < 2 or dump["num_class"] != classes or dump["num_tree_per_iteration"] != classes
                or [tree["tree_index"] for tree in trees] != list(range(classes))):
            raise ValueError("unexpected first-round tree layout")
        self.tables = [_leaf_table(tree) for tree in trees]
        self.visits = [np.zeros_like(counts) for _, counts in self.tables]

    def replay(self, frame, *, fit):
        options = dict(start_iteration=0, num_iteration=1, num_threads=self.threads)
        leaves = self.model.predict(frame, pred_leaf=True, **options)
        n = len(self.tables)
        if leaves.shape != (len(frame), n) or leaves.dtype.kind not in "iu":
            raise ValueError("invalid leaf matrix")
        logits = np.empty(leaves.shape)
        for i, (values, _) in enumerate(self.tables):
            ids = leaves[:, i]
            if (ids < 0).any() or (ids >= len(values)).any():
                raise ValueError("out-of-range leaf index")
            logits[:, i] = values[ids]
        raw = self.model.predict(frame, raw_score=True, **options)
        if not np.array_equal(logits, raw):
            raise ValueError("leaf outputs differ from raw predictions")
        scores = check_scores(self.model.predict(frame, **options), len(frame), n)
        exp = np.exp(logits - logits.max(1, keepdims=True))
        if (not np.allclose(exp / exp.sum(1, keepdims=True), scores, rtol=0, atol=1e-12)
                or not np.array_equal(logits.argmax(1), scores.argmax(1))):
            raise ValueError("leaf outputs differ from multiclass predictions")
        if fit:
            for i, counts in enumerate(self.visits):
                counts += np.bincount(leaves[:, i], minlength=len(counts))
        return leaves, scores

    def verify_fit(self):
        for counts, (_, expected) in zip(self.visits, self.tables, strict=True):
            if not np.array_equal(counts, expected):
                raise ValueError("fit visits differ from native leaf counts")


def summarize_leaves(fit_ids, labels, robots, weights, held_target_ids, target, classes):
    """For leaves touched by true target rows, attribute weights only to fit rows."""
    if (labels.ndim != 1 or not labels.size or any(v.shape != labels.shape for v in (fit_ids, robots, weights))
            or held_target_ids.ndim != 1 or labels.dtype.kind not in "iu" or not 0 <= target < classes
            or labels.min() < 0 or labels.max() >= classes or not np.isfinite(weights).all() or (weights <= 0).any()):
        raise ValueError("invalid fit rows or weights")
    keys = np.union1d(fit_ids[labels == target], held_target_ids)
    result = []
    for key in keys:
        mask = fit_ids == key
        if not mask.any():
            raise ValueError("no fit support for leaf")
        y, w = labels[mask], weights[mask]
        counts = np.bincount(y, minlength=classes)
        sums = np.bincount(y, weights=w, minlength=classes)
        result.append({"leaf_index": int(key), "fit_rows": len(y), "fit_robots": len(np.unique(robots[mask])),
                       "fit_class_counts": counts.tolist(), "fit_class_weight_sums": sums.tolist(),
                       "fit_weight_sum": float(w.sum()),
                       "fit_target_robots": len(np.unique(robots[mask & (labels == target)])),
                       "holdout_target_rows": int((held_target_ids == key).sum())})
    return result
