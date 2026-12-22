"""Compare two ordered series with unit mass per run, without forming a pair matrix."""
from collections import Counter
from fractions import Fraction
from itertools import accumulate
from math import lcm, prod

import numpy as np

from diagnosis_fit_runs import fit_run_layout
from diagnosis_sensor_ranks import COLUMNS, FAULT, NORMAL, _features, compare_column


def checked_layout(y, groups, times, names, expected):
    # Cut before filtering: even a single intervening third label ends a run.
    order, starts, lengths = fit_run_layout(y, groups, times, len(names))
    first = order[starts]
    cells = {}
    for robot, label, length in zip(groups[first], y[first], lengths, strict=True):
        cells.setdefault((str(robot), names[label]), []).append(int(length))
    actual = {key: dict(Counter(map(str, sizes))) for key, sizes in cells.items()}
    recorded = {(r, label): cell["length_counts"] for r, record in expected.items()
                for label, cell in record["by_class"].items()}
    if actual != recorded:
        raise ValueError("fit run length histograms changed")
    return order, cells


def _mass(values, lengths):
    if (values.dtype != np.float32 or values.ndim != 1 or not np.isfinite(values).all()
            or not lengths or any(type(n) is not int or n <= 0 for n in lengths)
            or sum(lengths) != len(values)):
        raise ValueError("expected nonempty float32 series and aligned positive run lengths")
    # Integer units preserve exact zero even when the denominators exceed int64.
    scale = lcm(*set(lengths))
    counts = Counter()
    start = 0
    for size in lengths:
        for x in values[start:start + size].tolist():
            counts[x] += scale // size
        start += size
    return counts, scale


def _check_by_run(fault, normal, f_sizes, n_sizes, masses, unit):
    """Independent exact calculation: search fault ranks, then average per normal run."""
    scale = prod(set(f_sizes))
    weights = np.repeat(np.array([scale // n for n in f_sizes], dtype=object), f_sizes)
    order = np.argsort(fault)
    prefix = list(accumulate(weights[order], initial=0))
    values = fault[order]
    left = np.searchsorted(values, normal, side="left").tolist()
    right = np.searchsorted(values, normal, side="right").tolist()
    greater = less = Fraction(0)
    start = 0
    for size in n_sizes:
        stop = start + size
        less += Fraction(sum(prefix[i] for i in left[start:stop]), scale * size)
        greater += Fraction(sum(prefix[-1] - prefix[i] for i in right[start:stop]), scale * size)
        start = stop
    equal = len(f_sizes) * len(n_sizes) - greater - less
    if (greater, equal, less) != tuple(Fraction(m, unit) for m in masses):
        raise ValueError("exact per-run ranks disagree")


def _summary(greater, equal, less, pairs, unit):
    total = pairs * unit
    if min(greater, equal, less) < 0 or greater + equal + less != total:
        raise ValueError("pair mass not conserved")
    delta = greater - less
    return {"signed_effect": delta / total, "tie_rate": equal / total,
            "direction": (delta > 0) - (delta < 0)}


def compare_runs(fault, normal, f_sizes, n_sizes, reference):
    f, fs = _mass(fault, f_sizes)
    n, ns = _mass(normal, n_sizes)
    raw = compare_column(fault, normal)
    keys = ("greater", "equal", "less", "pairs")
    if any(raw[k] != reference[k] for k in keys):
        raise ValueError("window counts differ from recorded sensor ranks")
    window = {k: raw[k] for k in keys}
    window.update(_summary(**window, unit=1))

    # Within one equal-value block no pair is strictly ordered.
    greater = equal = less = seen_f = seen_n = 0
    for x in sorted(f.keys() | n.keys()):
        greater += f[x] * seen_n
        equal += f[x] * n[x]
        less += n[x] * seen_f
        seen_f += f[x]
        seen_n += n[x]
    unit = fs * ns
    pairs = len(f_sizes) * len(n_sizes)
    _check_by_run(fault, normal, f_sizes, n_sizes, (greater, equal, less), unit)
    run = _summary(greater, equal, less, pairs, unit)
    # Large exact integers are strings so JSON clients do not silently round them.
    run.update(pairs=pairs, units_per_pair=str(unit), greater=str(greater),
               equal=str(equal), less=str(less))
    return {"window": window, "run": run, "reversed": window["direction"] * run["direction"] == -1}


def compare_robot(data, ordered_ids, robot, cells, names, reference):
    if set(reference["columns"]) != set(COLUMNS) or not np.all(data["groups"][ordered_ids] == robot):
        raise ValueError("different feature set or robot")
    series, lengths = [], []
    for label, key in ((FAULT, "fault_rows"), (NORMAL, "normal_rows")):
        sizes = cells.get((robot, label))
        ids = ordered_ids[data["y"][ordered_ids] == names.index(label)]
        if not sizes or len(ids) != sum(sizes) or len(ids) != reference[key]:
            raise ValueError("missing or misaligned run series")
        series.append(_features(data, ids))
        lengths.append(sizes)
    columns = {key: compare_runs(f, n, *lengths, reference["columns"][key])
               for key, f, n in zip(COLUMNS, series[0].T, series[1].T, strict=True)}
    return {"fault_rows": len(series[0]), "normal_rows": len(series[1]),
            "fault_runs": len(lengths[0]), "normal_runs": len(lengths[1]), "columns": columns}
