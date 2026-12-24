"""Aggregate paired holdout predictions by contiguous runs of the same true label."""
import numpy as np

from diagnosis_equal_runs import MODES
from diagnosis_fit_runs import MAX_GAP_NS, fit_run_layout

LIMITS = (1, 10, 30, 100)
BANDS = ("1", "2-10", "11-30", "31-100", "101+")
RULE = {"max_gap_ns": MAX_GAP_NS, "length_bands": list(BANDS),
        "fault_states": ["all_missed", "detected_wrong_only", "typed_at_least_once"],
        "normal_states": ["no_alarm", "any_false_alarm"], "transition_axes": list(MODES),
        "concentration": "three_largest_miss_counts_in_true_runs_over_total_misses",
        "undefined_rate": None}


def _summary(lengths, normal, n_normal, n_correct):
    """Reduce whole runs only. In a normal run, every non-normal prediction is an alarm."""
    count, windows = len(lengths), int(lengths.sum())
    result = {"runs": count, "windows": windows}
    states = []
    for i, mode in enumerate(MODES):
        if normal:
            alarm = lengths - n_normal[i]
            state = (alarm > 0).astype(int)
            result[mode] = {"false_alarm_windows": int(alarm.sum()), "alarmed_runs": int(state.sum()),
                            "alarmed_run_rate": int(state.sum()) / count if count else None}
        else:
            misses, hits = n_normal[i], n_correct[i]
            missed = misses == lengths
            typed = hits > 0
            state = np.where(missed, 0, np.where(typed, 2, 1))
            top = int(np.sort(misses)[-3:].sum())
            total = int(misses.sum())
            result[mode] = {
                "miss_windows": total, "correct_type_windows": int(hits.sum()),
                "wrong_type_windows": windows - total - int(hits.sum()),
                "all_missed_runs": int(missed.sum()), "all_missed_rate": int(missed.sum()) / count if count else None,
                "wrong_only_runs": int((state == 1).sum()), "typed_runs": int(typed.sum()),
                "typed_run_rate": int(typed.sum()) / count if count else None,
                "miss_windows_in_all_missed_runs": int(lengths[missed].sum()),
                "runs_with_misses": int(np.count_nonzero(misses)),
                "top3_miss_windows": top, "top3_miss_share": top / total if total else None}
        states.append(state)
    size = 2 if normal else 3
    matrix = np.zeros((size, size), dtype=np.int64)
    np.add.at(matrix, tuple(states), 1)
    result["transitions"] = matrix.tolist()
    return result


def summarize(labels, groups, times, predictions, names):
    """Cut the full holdout before filtering by robot, fault, or length."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    if (len(set(names)) != len(names) or "정상" not in names or set(predictions) != set(MODES)):
        raise ValueError("invalid names or prediction arms")
    order, starts, lengths = fit_run_layout(labels, groups, times, len(names))
    normal = names.index("정상")
    actual, robots = labels[order[starts]], groups[order[starts]].astype(str)
    n_normal, n_correct = [], []
    for mode in MODES:
        pred = np.asarray(predictions[mode])
        if (pred.shape != labels.shape or pred.dtype.kind not in "iu"
                or pred.min() < 0 or pred.max() >= len(names)):
            raise ValueError("expected aligned integer predictions in class range")
        n_normal.append(np.add.reduceat(pred[order] == normal, starts, dtype=np.int64))
        n_correct.append(np.add.reduceat((pred == labels)[order], starts, dtype=np.int64))
    n_normal, n_correct = np.array(n_normal), np.array(n_correct)

    def select(mask, healthy):
        return _summary(lengths[mask], healthy, n_normal[:, mask], n_correct[:, mask])

    def both(mask):
        return {"fault": select(mask & (actual != normal), False),
                "normal": select(mask & (actual == normal), True)}

    def classes(mask):
        return {name: select(mask & (actual == i), i == normal)
                for i, name in enumerate(names) if np.any(mask & (actual == i))}

    all_runs = np.ones(len(lengths), dtype=bool)
    band = np.searchsorted(LIMITS, lengths, side="left")
    return {"overall": both(all_runs), "by_class": classes(all_runs),
            "by_length": {k: both(band == i) for i, k in enumerate(BANDS)},
            "by_robot": {str(r): {**both(robots == r), "by_class": classes(robots == r)}
                         for r in np.unique(robots)}}


def check_totals(result, pair, names):
    """Reconcile each robot/class cell against the prior sparse *window* counts."""
    normal = names.index("정상")
    if set(result["by_robot"]) != set(pair["by_robot"]):
        raise ValueError("holdout roster differs")
    for robot, entries in pair["by_robot"].items():
        actual, before, after, weight = np.asarray(entries).T
        cells = result["by_robot"][robot]["by_class"]
        if set(cells) != {names[i] for i in actual}:
            raise ValueError("class support differs")
        for name, cell in cells.items():
            mask = actual == names.index(name)
            if cell["windows"] != weight[mask].sum():
                raise ValueError("robot window count differs")
            for mode, pred in zip(MODES, (before, after), strict=True):
                if name == "정상":
                    if cell[mode]["false_alarm_windows"] != weight[mask & (pred != normal)].sum():
                        raise ValueError("false alarms differ")
                elif (cell[mode]["miss_windows"] != weight[mask & (pred == normal)].sum()
                      or cell[mode]["correct_type_windows"] != weight[mask & (pred == actual)].sum()
                      or cell[mode]["wrong_type_windows"] != weight[mask & (pred != normal) & (pred != actual)].sum()):
                    raise ValueError("fault outcomes differ")
    full = pair["sensitivity"]["full"]
    fault, healthy = result["overall"]["fault"], result["overall"]["normal"]
    if fault["windows"] != full["fault_rows"] or healthy["windows"] != full["normal_rows"]:
        raise ValueError("holdout totals differ")
    for mode in MODES:
        if (fault[mode]["miss_windows"] != full[mode]["fault_miss_rows"]
                or fault[mode]["correct_type_windows"] != full[mode]["correct_fault_type_rows"]
                or fault[mode]["wrong_type_windows"] != full[mode]["wrong_fault_type_rows"]
                or healthy[mode]["false_alarm_windows"] != full[mode]["normal_false_alarm_rows"]):
            raise ValueError("overall outcomes differ")
