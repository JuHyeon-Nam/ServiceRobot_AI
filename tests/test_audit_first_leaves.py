"""Small synthetic integration for the frozen first-round audit."""
from collections import Counter
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import audit_first_leaves as audit


def fixture(monkeypatch):
    rng = np.random.default_rng(41)
    x = rng.normal(size=(240, 6))
    y = np.tile([0, 1, 2, 2, 2], 48)
    robots = np.repeat(["a", "b", "c", "d"], 60)
    data = dict(y=y, groups=robots)
    ids = {"fit": np.arange(180), "holdout": np.arange(180, 240)}
    weights = audit.class_weights(y[ids["fit"]], "sqrt_balanced")
    plan = {"class_order": ["other", audit.TARGET, "정상"], "threads": 2, "batch_rows": 17, "feature_policy": {}}
    part = {"sample_weight_sha256": audit.array_hash(weights, "<f8")}
    models = {m: lgb.LGBMClassifier(n_estimators=2, min_child_samples=limit, n_jobs=2, verbosity=-1)
              .fit(x[:180], y[:180], sample_weight=weights).booster_
              for m, limit in zip(audit.MODES, (5, 20), strict=True)}
    ref = {}
    for key, rows in ids.items():
        part[key + "_index_sha256"] = audit.array_hash(rows)
        part[key + "_labels_sha256"] = audit.array_hash(y[rows])
        part[key + "_assets"] = np.unique(robots[rows]).tolist()
        group = {"rows": len(rows), "actual_target": int((y[rows] == 1).sum()), "by_mode": {}}
        for mode, model in models.items():
            by_robot = {}
            for robot in part[key + "_assets"]:
                chosen = rows[robots[rows] == robot]
                scores = model.predict(x[chosen], num_iteration=1, num_threads=2)
                cells = audit._cells(y[chosen], scores, np.full(len(chosen), -1))
                hist = Counter(map(tuple, cells.tolist()))
                by_robot[robot] = [[1, 1, [[*k, n] for k, n in hist.items()]]]
            group["by_mode"][mode] = by_robot
        ref[key] = group
    monkeypatch.setattr(audit.prior, "_frame", lambda data, rows, policy: x[rows])
    return plan, part, data, (ids, models, ref, weights)


@pytest.mark.parametrize("change", [None, "weights", "fit", "holdout", "robot", "rank", "support", "start"])
def test_split_and_prior_histograms(monkeypatch, change):
    plan, part, data, inputs = fixture(monkeypatch)
    ids, _, ref, w = inputs
    spans = ref["holdout"]["by_mode"]["control"]["d"]
    if change == "weights":
        w[0] += 0.01
    elif change in ("fit", "holdout"):
        ids[change][:] = ids[change][::-1]
    elif change == "robot":
        part["fit_assets"].pop()
    elif change == "rank":
        next(row for row in spans[0][2] if row[0] == 1)[2] += 1
    elif change == "support":
        ref["fit"]["actual_target"] += 1
    elif change == "start":
        spans[0][0] = 2
    if change:
        with pytest.raises(ValueError):
            audit.partition(plan, part, data, inputs)
        return
    result = audit.partition(plan, part, data, inputs)
    assert result["fit_support"] == [36, 36, 108]
    for row in result["by_mode"].values():
        for tree in row["trees"].values():
            assert sum(leaf["fit_class_counts"][1] for leaf in tree) == 36
            assert sum(leaf["holdout_target_rows"] for leaf in tree) == 12
        assert sum(v[-1] for v in row["routes"]["holdout"]) == 12


@pytest.mark.parametrize("sub", ["data", "models", "existing", "serving", audit.SOURCE.name])
def test_reject_overwriting_inputs(monkeypatch, tmp_path, sub):
    monkeypatch.setattr(audit, "SERVING", tmp_path / "serving")
    monkeypatch.setattr(audit, "_prepare", lambda *_: pytest.fail("unexpected model load"))
    out = tmp_path / sub / "output"
    if sub == "existing":
        out.mkdir(parents=True)
    with pytest.raises(ValueError):
        audit.audit(tmp_path / "data", tmp_path / "models", out)


def test_changed_input_has_no_completion_report(monkeypatch, tmp_path):
    path = tmp_path / "input"
    path.write_text("x")
    plan = {"lineage_sha256": {"input": audit.file_sha256(path)}}
    monkeypatch.setattr(audit, "_prepare", lambda *_: (plan, {"input": path}, {}, {}))
    path.write_text("changed")
    out = tmp_path / "output"
    with pytest.raises(ValueError, match="inputs changed"):
        audit.audit(tmp_path / "data", tmp_path / "models", out)
    assert "audit_failed" in (out / "training_events.jsonl").read_text()
    assert not (out / "first_leaves_report.json").exists()
