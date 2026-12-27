"""Unweighted, paired in-sample counts. No score rows survive a batch."""
import numpy as np
from sklearn.metrics import confusion_matrix

from diagnosis_score_ranks import MODES, RULE, _columns, _check_sorted

FIT_RULE = {k: RULE[k] for k in ("axes", "score", "winner", "ties", "true_rank", "cell_axes")}
FIT_RULE.update(unit="fit_window", weighting="none", matrix_axes=["actual", "predicted"],
                rank_bins="1_to_class_count", zero_support="omit_robot_class_only")


class FitCounts:
    def __init__(self, names, assets):
        self.names, self.assets = names, assets
        n, r = len(names), len(assets)
        if (n < 2 or len(set(names)) != n or "정상" not in names
                or not r or len(set(assets)) != r):
            raise ValueError("invalid class or robot roster")
        self.normal = names.index("정상")
        self.pairs = np.zeros((r, n, n, n), dtype=np.int64)
        self.ranks = np.zeros((r, n, 2, 2, n), dtype=np.int64)
        self.matrices = np.zeros((2, n, n), dtype=np.int64)

    def add(self, labels, codes, scores):
        y, codes = np.asarray(labels), np.asarray(codes)
        n = len(self.names)
        if (not y.size or y.ndim != 1 or codes.shape != y.shape or set(scores) != set(MODES)
                or y.dtype.kind not in "iu" or y.min() < 0 or y.max() >= n or codes.dtype.kind not in "iu"
                or codes.min() < 0 or codes.max() >= len(self.assets)):
            raise ValueError("invalid aligned fit labels, robots or modes")
        columns = []
        for mode in MODES:
            s = np.asarray(scores[mode])
            if (s.shape != (len(y), n) or s.dtype.kind != "f" or not np.isfinite(s).all()
                    or np.any(s < 0) or np.any(s > 1) or not np.allclose(s.sum(1), 1, rtol=0, atol=1e-10)):
                raise ValueError("invalid native scores")
            cols = _columns(s, y, self.normal)
            _check_sorted(s, y, self.normal, cols)
            columns.append(cols[:3])
        for axis, (pred, rank, tied) in enumerate(columns):
            np.add.at(self.ranks, (codes, y, axis, tied.astype(int), rank), 1)
            self.matrices[axis] += confusion_matrix(y, pred, labels=np.arange(n))
        np.add.at(self.pairs, (codes, y, columns[0][0], columns[1][0]), 1)

    def result(self, expected_counts):
        # Training fingerprints store support in class-major order.
        support = self.pairs.sum(axis=(2, 3))
        if not np.array_equal(support.T, expected_counts):
            raise ValueError("fit robot/class counts differ")
        cm = np.stack([self.pairs.sum(axis=3), self.pairs.sum(axis=2)], axis=2)
        if not np.array_equal(cm.sum(axis=0).transpose(1, 0, 2), self.matrices):
            raise ValueError("paired marginals differ from independent confusion matrices")
        for axis in range(len(MODES)):
            ranks = self.ranks[:, :, axis]
            hits = np.diagonal(cm[:, :, axis, :], axis1=1, axis2=2)
            if (not np.array_equal(ranks.sum(axis=(2, 3)), support)
                    or np.any(hits < ranks[:, :, 0, 0]) or np.any(hits > ranks[:, :, :, 0].sum(axis=2))):
                raise ValueError("rank totals or top predictions differ")

        def by_class(counts, ranks):
            return {name: {"windows": int(counts[i]), **{
                mode: {"sole": ranks[i, axis, 0].tolist(), "tied": ranks[i, axis, 1].tolist()}
                for axis, mode in enumerate(MODES)}}
                for i, name in enumerate(self.names) if counts[i]}

        robots = {}
        for r, robot in enumerate(self.assets):
            cube = self.pairs[r]
            cells = [[int(a), int(b), int(c), int(cube[a, b, c])] for a, b, c in np.argwhere(cube)]
            robots[robot] = {"paired_counts": cells, "by_class": by_class(support[r], self.ranks[r])}
        return {"windows": int(support.sum()), "by_robot": robots,
                "by_class": by_class(support.sum(0), self.ranks.sum(0)),
                "confusion_matrix": {mode: m.tolist() for mode, m in zip(MODES, self.matrices, strict=True)}}
