"""Directional comparisons of retained windows, not predictions or independent failures."""
import numpy as np

import pdm_runtime

FAULT = "E-INF-E"
NORMAL = "정상"
CHANNELS = ("batteryLevel", "speed", "degree", "collision", "obstacle")
DYNAMIC = (0, 1, 4, 5, 6)
STATS = ("mean", "std", "last10_minus_first10")
COLUMNS = [f"{stat}.{channel}" for stat in STATS for channel in CHANNELS]


def _distribution(values):
    if not len(values):
        return None
    q1, median, q3 = np.quantile(values.astype(np.float64), [.25, .5, .75], method="linear")
    return {"q1": float(q1), "median": float(median), "q3": float(q3),
            "constant": bool(values.min() == values.max())}


def compare_column(fault, normal):
    """Count strict comparisons and ties on the original float32 model inputs."""
    fault, normal = np.asarray(fault), np.asarray(normal)
    if any(v.ndim != 1 or v.dtype != np.float32 or not np.isfinite(v).all() for v in (fault, normal)):
        raise ValueError("expected finite float32 feature vectors")
    pairs = len(fault) * len(normal)
    if pairs > np.iinfo(np.int64).max:
        raise ValueError("pair count outside int64")
    ordered = np.sort(normal)
    left = np.searchsorted(ordered, fault, side="left")
    right = np.searchsorted(ordered, fault, side="right")
    greater = int(left.sum(dtype=np.int64))
    less = pairs - int(right.sum(dtype=np.int64))
    return {"fault": _distribution(fault), "normal": _distribution(normal),
            "greater": greater, "equal": pairs - greater - less, "less": less, "pairs": pairs,
            "signed_effect": (greater - less) / pairs if pairs else None}


def _crosscheck(fault, normal, result):
    # Independently sweep the union of distinct values; also check interpolated quartiles.
    values, inverse = np.unique(np.concatenate((fault, normal)), return_inverse=True)
    f = np.bincount(inverse[:len(fault)], minlength=len(values))
    n = np.bincount(inverse[len(fault):], minlength=len(values))
    greater = int(f @ (np.cumsum(n) - n))
    less = int(n @ (np.cumsum(f) - f))
    if (greater, int(f @ n), less) != (result["greater"], result["equal"], result["less"]):
        raise ValueError("frequency sweep disagrees with rank counts")
    for name, array in (("fault", fault), ("normal", normal)):
        if not len(array):
            if result[name] is not None:
                raise ValueError("expected absent distribution")
            continue
        ordered = np.sort(array.astype(np.float64))
        for k, key in enumerate(("q1", "median", "q3"), start=1):
            i, rem = divmod(k * (len(array) - 1), 4)
            expected = (ordered[i] * (4 - rem) + ordered[i + bool(rem)] * rem) / 4
            if expected != result[name][key]:
                raise ValueError("quartile interpolation differs")


def _features(data, indices):
    if tuple(pdm_runtime.MODEL_DYN_IDX) != DYNAMIC:
        raise ValueError("unexpected sensor channel order")
    features = np.empty((len(indices), len(COLUMNS)), dtype=np.float32)
    size = pdm_runtime.FEATURE_BATCH_ROWS
    for offset in range(0, len(indices), size):
        ids = indices[offset:offset + size]
        raw = data["X"][ids]
        block = pdm_runtime.make_feature_matrix(raw, data["S"][ids])[:, 150:165]
        # Check the column contract directly against the source histories, one sensor at a time.
        for j, channel in enumerate(DYNAMIC):
            x = np.ascontiguousarray(raw[:, :, channel], dtype=np.float32)
            expected = (x.mean(1), x.std(1), x[:, -10:].mean(1) - x[:, :10].mean(1))
            for k, vector in enumerate(expected):
                if not np.array_equal(vector, block[:, k * len(CHANNELS) + j]):
                    raise ValueError("runtime and independent sensor columns differ")
        features[offset:offset + len(ids)] = block
    return features


def compare_robot(data, indices, labels):
    """Compute all fifteen columns from one preverified fit robot, without fitting."""
    indices = np.asarray(indices)
    if (indices.ndim != 1 or not indices.size or indices.dtype.kind not in "iu"
            or indices.min() < 0 or indices.max() >= len(data["y"]) or np.any(indices[1:] <= indices[:-1])
            or len(np.unique(data["groups"][indices])) != 1):
        raise ValueError("expected ordered, unique rows of one fit robot")
    fault, normal = (_features(data, indices[data["y"][indices] == labels.index(name)])
                     for name in (FAULT, NORMAL))
    columns = {}
    for key, f, n in zip(COLUMNS, fault.T, normal.T, strict=True):
        row = compare_column(f, n)
        _crosscheck(f, n, row)
        columns[key] = row
    return {"fault_rows": len(fault), "normal_rows": len(normal),
            "missing_groups": [k for k, v in ((FAULT, fault), (NORMAL, normal)) if not len(v)],
            "columns": columns}
