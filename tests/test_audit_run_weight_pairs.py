"""Same-window transitions cannot be recovered by subtracting confusion matrices."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import audit_run_weight_pairs as pairs
from benchmark_diagnosis import write_json


def test_same_totals_can_hide_opposite_changes():
    actual, control = [1, 1, 1, 1], [1, 1, 0, 0]
    same = pairs.paired_counts(actual, control, control, 2)
    swapped = pairs.paired_counts(actual, control, [0, 0, 1, 1], 2)
    assert same == [[1, 0, 0, 2], [1, 1, 1, 2]]
    assert swapped == [[1, 0, 1, 2], [1, 1, 0, 2]]


def test_direction_and_marginals_with_type_confusion():
    y, before, after = np.array([[2, 1, 0, 1, 2], [1, 0, 1, 0, 0], [0, 1, 0, 1, 2]])
    rows = pairs.paired_counts(y, before, after, 3)
    assert rows == [[0, 1, 0, 1], [1, 0, 1, 2], [2, 0, 2, 1], [2, 1, 0, 1]]
    cube = np.zeros((3, 3, 3), int)
    for a, b, c, count in rows:
        cube[a, b, c] = count
    for axis, pred in ((2, before), (1, after)):
        np.testing.assert_array_equal(cube.sum(axis), np.bincount(3 * y + pred, minlength=9).reshape(3, 3))


@pytest.mark.parametrize("bad", [[], [1], [0, 1.1], [-1, 0], [2, 1], [[1], [0]], ["0", "1"]])
def test_reject_bad_pairs(bad):
    with pytest.raises(ValueError):
        pairs.paired_counts([1, 0], bad, [1, 1], 2)


def test_protect_existing_counts_and_require_bound_plan(tmp_path):
    out = tmp_path / "paired_counts.json"
    write_json(out, {"prior": True})
    with pytest.raises(ValueError, match="new paired"):
        pairs.audit(tmp_path / "missing", tmp_path)
    assert pairs._read(out) == {"prior": True}
    other = tmp_path / "other"
    other.mkdir()
    write_json(other / "run_plan.json", {})
    write_json(other / "weight_report.json", {"plan_sha256": "stale"})
    with pytest.raises(ValueError, match="run_plan"):
        pairs.audit(tmp_path / "missing", other)
    assert not (other / "paired_counts.json").exists()


def test_refuse_reordered_holdout_before_prediction(tmp_path):
    folder = tmp_path / "split-100"
    folder.mkdir()
    path = folder / "weight_partition.json"
    write_json(path, {"split_seed": 100})
    part = dict(split_seed=100, holdout_assets=["a"], holdout_index_sha256=pairs.array_hash(np.array([1, 0])))
    item = dict(split_seed=100, report_sha256=pairs.file_sha256(path))
    with pytest.raises(ValueError, match="holdout order"):
        pairs.replay(tmp_path, {"class_order": ["x", "y"]}, part, item, {"groups": np.array(["a", "a"])})
