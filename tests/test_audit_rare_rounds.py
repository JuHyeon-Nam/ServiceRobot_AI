"""Synthetic full replay, overlap, and provenance checks."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import audit_rare_rounds as audit


class Model:
    def __init__(self, labels):
        self.labels = np.array(labels)

    def predict(self, frame, *, num_iteration, num_threads, raw_score=False, start_iteration=0):
        assert num_threads == 2
        raw = np.eye(3)[self.labels[frame]] * num_iteration
        if raw_score:
            return raw
        return np.exp(raw) / np.exp(raw).sum(1, keepdims=True)


def inputs(monkeypatch):
    plan = {"class_order": ["other", "E-RBT-N", "정상"], "batch_rows": 2, "rounds": 3,
            "feature_policy": {}, "threads": 2}
    data = {"y": np.array([1, 1, 1, 2, 0, 2, 2]), "groups": np.array(list("aabbbcc"))}
    models = {"control": Model([1, 0, 1, 1, 2, 0, 1]), "child160": Model([1, 0, 2, 2, 1, 0, 1])}
    reference, matrices = {}, {}
    for robot in "abc":
        mask = data["groups"] == robot
        cells = Counter(zip(data["y"][mask], *(m.labels[mask] for m in models.values())))
        reference[robot] = [[*k, v] for k, v in sorted(cells.items())]
    for mode, m in models.items():
        cm = np.zeros((3, 3), dtype=int)
        np.add.at(cm, (data["y"], m.labels), 1)
        matrices[mode] = cm.tolist()
    monkeypatch.setattr(audit, "_frame", lambda data, ids, spec: ids)
    return plan, data, np.array([5, 1, 2, 0, 6, 3, 4]), models, reference, matrices


def test_fixed_cohort_with_joint_calls_misses_and_false_alarms(monkeypatch):
    result = audit.replay(*inputs(monkeypatch))
    assert result["actual_target"] == 3 and result["called_by_either"] == 5
    assert result["intersection"] == 2 and result["union"] == 6 and result["rows"] == 7
    for robots in result["by_mode"].values():
        assert set(robots) == set("abc")
        assert sum(row[-1] for row in robots["c"][-1][2]) == 1
        assert sum(row[-1] for row in robots["a"][-1][2] if row[:2] == [1, 0]) == 1
    assert any(row[:2] == [0, 1] for row in result["by_mode"]["child160"]["b"][-1][2])


@pytest.mark.parametrize("change", ["robot", "mode", "extra", "joint", "label", "cm", "duplicate"])
def test_full_replay_must_match_before_prefixes(monkeypatch, change):
    plan, data, ids, models, reference, matrices = inputs(monkeypatch)
    if change == "robot":
        del reference["c"]
    elif change == "mode":
        del models["control"]
    elif change == "extra":
        reference["a"].append([1, 1, 1, 0])
    elif change == "joint":
        reference["b"][0][2] = 0
    elif change == "label":
        data["y"][5] = 1
    elif change == "cm":
        matrices["control"][0][1] += 1
    elif change == "duplicate":
        ids[0] = ids[1]
    monkeypatch.setattr(audit, "trajectory", lambda *a, **kw: pytest.fail("unexpected prefix"))
    with pytest.raises(ValueError):
        audit.replay(plan, data, ids, models, reference, matrices)


@pytest.mark.parametrize("directory", ["data", "models", "existing", "serving"])
def test_output_guard(tmp_path, directory, monkeypatch):
    serving, data, models = (tmp_path / k for k in ("serving", "data", "models"))
    monkeypatch.setattr(audit.train, "SERVING", serving)
    monkeypatch.setattr(audit, "_prepare", lambda *_: pytest.fail("unexpected preflight"))
    output = tmp_path / directory / "run"
    if directory == "existing":
        output.mkdir(parents=True)
    with pytest.raises(ValueError):
        audit.audit(data, models, output)


def test_prior_artifact_hash_is_required_before_inference(tmp_path, monkeypatch):
    monkeypatch.setattr(audit.train, "_prepare", lambda _: ({"lineage_sha256": {}}, {}, {}, {}))
    (tmp_path / "child_report.json").write_text("{}")
    with pytest.raises(ValueError, match="unexpected input"):
        audit._prepare(tmp_path, tmp_path)


def test_changed_inputs_leave_only_failed_event(tmp_path, monkeypatch):
    path = tmp_path / "source"
    path.write_text("first")
    plan = {"lineage_sha256": {"source": audit.file_sha256(path)}}
    monkeypatch.setattr(audit, "_prepare", lambda *_: (plan, {"source": path}, {}, {}))
    path.write_text("second")
    output = tmp_path / "results"
    with pytest.raises(ValueError, match="inputs changed"):
        audit.audit(tmp_path / "data", tmp_path / "models", output)
    assert "audit_failed" in (output / "training_events.jsonl").read_text()
    assert not (output / "rare_rounds_report.json").exists()
