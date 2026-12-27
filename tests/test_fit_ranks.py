"""Synthetic rank, fit isolation and bounded replay tests. No AI-Hub payloads."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import audit_fit_ranks as audit
from diagnosis_fit_ranks import FitCounts, MODES

NAMES = ["A", "정상", "E"]


def fixture():
    y = np.array([0, 2, 1, 2, 0, 2, 1, 0])
    groups = np.array(list("axabbbxa"))
    fit = np.array([0, 2, 3, 4, 5, 7])
    roster = ["a", "b"]
    part = dict(split_seed=100, fit_assets=roster, holdout_assets=["x"], fit_rows=6, holdout_rows=2,
                fit_index_sha256=audit.array_hash(fit), holdout_index_sha256=audit.array_hash(np.array([1, 6])),
                fit_assets_sha256=audit.spec_hash(roster), fit_labels_sha256=audit.array_hash(y[fit]),
                fit_robot_codes_sha256=audit.array_hash(np.array([0, 0, 1, 1, 1, 0])),
                fit_counts_sha256=audit.array_hash(np.array([[2, 1], [1, 0], [0, 2]])),
                sample_weight_sha256=audit.array_hash(audit.class_weights(y[fit], "sqrt_balanced"), "<f8"),
                holdout_labels_sha256=audit.array_hash(y[[1, 6]]))
    return {"y": y, "groups": groups}, part


@pytest.mark.parametrize("key", ["fit_index_sha256", "holdout_index_sha256", "fit_assets_sha256", "fit_labels_sha256",
                                 "fit_robot_codes_sha256", "fit_counts_sha256", "sample_weight_sha256",
                                 "holdout_labels_sha256", "overlap", "missing"])
def test_unchanged_fit_required(key):
    data, part = fixture()
    if key == "overlap":
        part["fit_assets"].append("x")
    elif key == "missing":
        data["groups"][5] = "d"
    else:
        part[key] = "changed"
    with pytest.raises(ValueError):
        audit.fit_rows(data, part, NAMES)


def test_paired_marginals_and_tied_truth():
    acc = FitCounts(NAMES, ["a", "b"])
    y = np.array([0, 1, 2, 2])
    s = np.array([[.5, .5, 0], [.6, .2, .2], [0, .5, .5], [0, 0, 1]])
    t = np.eye(3)[[1, 1, 0, 2]]
    acc.add(y, np.array([0, 0, 1, 1]), dict(zip(MODES, (s, t))))
    counts = np.array([[1, 0], [1, 0], [0, 2]])
    out = acc.result(counts)
    assert out["confusion_matrix"]["control"] == [[1, 0, 0], [1, 0, 0], [0, 1, 1]]
    assert out["confusion_matrix"]["leaves31"] == [[0, 1, 0], [0, 1, 0], [1, 0, 1]]
    assert out["by_robot"]["a"]["paired_counts"] == [[0, 0, 1, 1], [1, 0, 1, 1]]
    assert out["by_class"]["E"]["control"] == {"sole": [1, 0, 0], "tied": [1, 0, 0]}
    assert out["by_class"]["정상"]["control"]["tied"] == [0, 1, 0]
    assert "A" not in out["by_robot"]["b"]["by_class"]
    with pytest.raises(ValueError, match="counts"):
        acc.result(counts + 1)
    acc.matrices[0, 0, 0] += 1
    with pytest.raises(ValueError, match="marginals"):
        acc.result(counts)


@pytest.mark.parametrize("case", ["score", "negative", "sum", "axis", "shape", "robot", "label", "float", "empty"])
def test_reject_bad_batch(case):
    acc = FitCounts(NAMES, ["r"])
    y, codes = np.array([0]), np.array([0])
    scores = {mode: np.array([[.25, .25, .5]]) for mode in MODES}
    if case in ("score", "negative", "sum"):
        scores["leaves31"][0, 0] = {"score": np.nan, "negative": -.25, "sum": .3}[case]
    elif case == "axis":
        del scores["control"]
    elif case == "shape":
        scores["control"] = np.ones((2, 3)) / 3
    elif case == "robot":
        codes[0] = 1
    elif case == "label":
        y[0] = 3
    elif case == "float":
        y = y.astype(float)
    else:
        y = y[:0]
    with pytest.raises(ValueError):
        acc.add(y, codes, scores)
    assert not acc.pairs.any() and not acc.matrices.any() and not acc.ranks.any()


@pytest.mark.parametrize("batch", [1, 4, 6, 10])
def test_only_fit_rows_and_partial_batch(tmp_path, monkeypatch, batch):
    data, part = fixture()
    fit, codes, counts = audit.fit_rows(data, part, NAMES)
    data.update(X=np.arange(8), S=np.arange(8))
    seen = []

    def features(x, s):
        assert len(x) <= batch and np.array_equal(x, s)
        seen.extend(x.tolist())
        return x

    def predict(frame, *, num_threads):
        assert num_threads == 2
        return np.eye(3)[data["y"][frame]]

    models = {k: SimpleNamespace(predict=predict) for k in MODES}
    plan = dict(batch_rows=batch, prediction_threads=2, class_order=NAMES, feature_policy={},
                partitions=[part], lineage_sha256={})
    monkeypatch.setattr(audit, "_prepare", lambda *_: (plan, {}, data, {100: (fit, codes, counts, models)}))
    monkeypatch.setattr(audit, "make_feature_matrix_batched", features)
    monkeypatch.setattr(audit, "policy_frame", lambda x, *_: x)
    out = tmp_path / "result"
    report = audit.audit(tmp_path / "data", tmp_path / "models", out)
    assert seen == [0, 2, 3, 4, 5, 7]
    assert report["fit_only"] and not report["holdout_repredicted"] and not report["model_trained"]
    item = report["completed_partitions"][0]
    result = audit._read(out / item["report_file"], item["report_sha256"])
    assert result["windows"] == 6 and result["confusion_matrix"]["control"] == np.diag([3, 1, 2]).tolist()
    assert result["plan_sha256"] == audit.file_sha256(out / "run_plan.json")
    with pytest.raises(ValueError, match="new directory"):
        audit.audit(tmp_path / "data", tmp_path / "models", out)


@pytest.mark.parametrize("change", ["plan", "input", "indices"])
def test_no_success_on_drift(tmp_path, monkeypatch, change):
    data, part = fixture()
    fit, codes, counts = audit.fit_rows(data, part, NAMES)
    plan = {"partitions": [part], "lineage_sha256": {}}
    monkeypatch.setattr(audit, "_prepare", lambda *_: (plan, {}, data, {100: (fit, codes, counts, {})}))
    if change == "indices":
        fit[0] = 1
    else:
        def drift(*args):
            if change == "plan":
                plan["other"] = True
            else:
                (tmp_path / "evidence").write_bytes(b"changed")
            return {}
        if change == "input":
            evidence = tmp_path / "evidence"
            evidence.write_bytes(b"earlier")
            paths = {"old": evidence}
            plan["lineage_sha256"] = audit._hashes(paths)
            monkeypatch.setattr(audit, "_prepare", lambda *_: (plan, paths, data, {100: None}))
        monkeypatch.setattr(audit, "_partition", drift)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="changed"):
        audit.audit(tmp_path / "data", tmp_path / "models", out)
    assert not (out / "fit_ranks_report.json").exists() and not (out / "split-100.json").exists()
    assert json.loads((out / "training_events.jsonl").read_text().splitlines()[-1])["event"] == "audit_failed"
