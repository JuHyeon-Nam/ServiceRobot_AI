"""Synthetic run boundaries and decision pairs, not performance estimates."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from diagnosis_e_runs import ALTERNATIVE, NORMAL, TARGET, summarize

NAMES = [NORMAL, "other", TARGET, ALTERNATIVE]


def sample():
    times = [f"2026-01-01T00:0{m}:00Z" for m in (0, 1, 2, 3, 4, 6, 7, 8, 0, 1)]
    return (np.array([2, 2, 1, 2, 2, 2, 2, 0, 2, 2]),
            np.array(["a"] * 8 + ["b"] * 2), np.array(times),
            np.array([2, 0, 1, 2, 2, 2, 1, 0, 2, 2]),
            np.array([0, 2, 2, 2, 2, 1, 0, 2, 2, 2]))


def test_boundary_before_filter_and_bidirectional_changes():
    inputs = sample()
    out = summarize(*inputs, NAMES)
    assert out["holdout_runs"] == 6 and out["holdout_windows"] == 10
    assert "2026-01" not in json.dumps(out)
    classes = out["by_actual"]
    e = classes[TARGET]
    assert (e["windows"], e["runs"]) == (8, 4)
    assert e["prediction_pairs"] == [[4, 1, 1], [1, 0, 0], [0, 1, 0]]
    assert e["both"]["runs"] == 2 and e["neither"]["windows"] == 1
    assert e["control_only"]["runs"] == 2 and e["child20_only"]["runs"] == 1
    assert e["change_runs"] == 2 and e["bidirectional_runs"] == 1
    assert e["by_robot"]["a"]["runs"] == 3 and e["by_robot"]["b"]["runs"] == 1
    assert classes[NORMAL]["prediction_pairs"][1][0] == 1
    assert classes[ALTERNATIVE]["by_robot"] == {}
    assert classes[ALTERNATIVE]["control_only"]["top3_share"] is None
    order = np.random.default_rng(2).permutation(10)
    assert summarize(*(x[order] for x in inputs), NAMES) == out


def test_top_three_are_directional_counts_not_run_lengths_or_robot_averages():
    # The longest run has no changes. Two runs have the same matrix.
    sizes = [10, 4, 3, 3, 2, 1]
    robots = np.repeat(["a", "b", "c", "d", "e", "f"], sizes)
    times = [f"2026-01-01T00:00:{i:02}Z" for i in range(len(robots))]
    e = np.full(len(robots), 2)
    out = summarize(e, robots, times, e, np.where(robots == "a", 2, 0), NAMES)["by_actual"][TARGET]
    assert out["control_only"] == {"windows": 13, "runs": 5, "top3_counts": [4, 3, 3], "top3_share": 10 / 13}
    assert out["child20_only"]["top3_share"] is None
    assert out["by_robot"]["b"]["control_only"]["top3_share"] == 1


def test_identical_run_matrices_keep_multiplicity_and_exact_gap():
    times = ["2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z",
             "2026-01-01T00:02:00.000000001Z", "2026-01-01T00:03:00.000000001Z"]
    a = [3] * 4
    out = summarize(a, ["r"] * 4, times, [2] * 4, a, NAMES)["by_actual"][ALTERNATIVE]
    assert out["by_robot"]["r"]["histogram"] == [[0, 0, 2, 0, 0, 0, 0, 0, 0, 2]]
    assert out["control_only"]["top3_counts"] == [2, 2]


@pytest.mark.parametrize("arm", [3, 4])
@pytest.mark.parametrize("bad", [-1, 4, 1.0, True, None])
def test_invalid_predictions_even_outside_focus(arm, bad):
    data = list(sample())
    if bad is None:
        data[arm] = data[arm][:-1]
    else:
        data[arm] = data[arm].astype(type(bad))
        data[arm][2] = bad
    with pytest.raises(ValueError, match="prediction"):
        summarize(*data, NAMES)


@pytest.mark.parametrize("names", [NAMES[:-1], NAMES + [NORMAL], ["normal", "other", TARGET, ALTERNATIVE]])
def test_invalid_axis(names):
    with pytest.raises(ValueError, match="class names"):
        summarize(*sample(), names)


def test_duplicate_time_outside_focus():
    inputs = sample()
    inputs[2][2] = inputs[2][1]
    with pytest.raises(ValueError, match="duplicate"):
        summarize(*inputs, NAMES)
