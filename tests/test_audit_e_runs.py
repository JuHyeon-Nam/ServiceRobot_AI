"""Exercise the replay guard with small synthetic models, never the real holdout."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_e_runs as audit
import audit_holdout_runs as runs
from test_benchmark_small_child import tiny_child


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    plan, paths, data, indices = inputs = tiny_child(tmp_path)
    monkeypatch.setattr(audit.train, "_prepare", lambda _: inputs)
    monkeypatch.setattr(audit.train, "verify_previous", lambda *_: None)
    original = data.copy()
    folder = tmp_path / "experiment"
    item = audit.train.benchmark(tmp_path / "data", folder, tmp_path / "old")["completed_partitions"][0]
    rows = audit._read(folder / item["report_file"], item["report_sha256"])["experiments"]
    weights = {m: folder / "split-100" / m / "full.lgb.txt" for m in audit.MODES}
    names, part, held = plan["class_order"], plan["partitions"][0], indices[100][1]
    times = np.array([f"2026-01-01T00:{i // 60:02}:{i % 60:02}Z" for i in range(len(data["y"]))])
    y, robots = original["y"][held], original["groups"][held]
    frame = audit._frame(original, held, plan["feature_policy"])
    predictions, sizes = {}, {}
    for mode, path in weights.items():
        model = audit.lgb.Booster(model_file=str(path))
        predictions[mode] = model.predict(frame, num_threads=2).argmax(axis=1)
        sizes[mode] = audit.tree_sizes(model, "control", 2 * len(names))
    base = runs.summarize(y, robots, times[held], dict.fromkeys(runs.MODES, predictions["control"]), names)
    pair = audit.compare(y, robots, times[held], audit.previous._old_axes(predictions), names,
                         audit.previous._old_axes(rows), base)
    audit.previous._rename(pair)
    pair["tree_sizes"] = sizes
    return {**plan, "threads": 2}, part, original, times, (held, weights, rows, pair)


@pytest.mark.parametrize("change", [None, "order", "labels", "time", "model", "native", "sizes", "metrics",
                                    "robot", "pairs", "candidate_runs", "normal_runs", "score"])
def test_restore_and_compare(synthetic, change, monkeypatch):
    plan, part, data, times, (held, weights, rows, pair) = synthetic
    if change == "order":
        held[:] = held[::-1]
    elif change == "labels":
        data["y"][held[0]] += 1
    elif change == "time":
        times[held] = times[held[0]]
    elif change == "model":
        weights["child20"].write_bytes(b"invalid")
    elif change == "native":
        rows["child20"]["native_parameters"]["min_data_in_leaf"] = 40
    elif change == "sizes":
        pair["tree_sizes"]["control"]["trees"] += 1
    elif change == "metrics":
        rows["control"]["holdout_metrics"]["macro_f1"] = -1
    elif change == "robot":
        rows["child20"]["per_robot_class_metrics"].clear()
    elif change == "pairs":
        pair["by_robot"][part["holdout_assets"][0]][0][-1] += 1
    elif change == "candidate_runs":
        pair["runs"]["overall"]["fault"]["child20"]["typed_runs"] += 1
    elif change == "normal_runs":
        pair["runs"]["overall"]["normal"]["transitions"][0][0] += 1
    elif change == "score":
        monkeypatch.setattr(audit.lgb.Booster, "predict", lambda *_args, **_kw: np.full((len(held), 9), np.nan))
    if change:
        with pytest.raises(ValueError):
            audit.replay(*synthetic)
        return
    stats = audit.replay(*synthetic)
    assert stats["holdout_windows"] == len(held)
    assert stats["holdout_runs"] == sum(row["runs"] for row in pair["runs"]["overall"].values())
    assert "2026-01-01" not in json.dumps(stats)


@pytest.mark.parametrize("change", [False, True])
def test_freeze_before_replay_and_recheck_sources(tmp_path, monkeypatch, change):
    source = tmp_path / "source.json"
    source.write_text("{}")
    out = tmp_path / "audit"
    plan = {"lineage_sha256": {"source": audit.file_sha256(source)}, "partitions": [{"split_seed": 100}]}
    monkeypatch.setattr(audit, "_prepare", lambda *_: (plan, {"source": source}, {}, [], {100: ()}))

    def replay(*args):
        assert json.loads((out / "run_plan.json").read_text()) == plan
        if change:
            source.write_text("changed")
        return {"holdout_runs": 1, "holdout_windows": 2}

    monkeypatch.setattr(audit, "replay", replay)
    args = tmp_path / "data", tmp_path / "models", out
    if change:
        with pytest.raises(ValueError, match="inputs changed"):
            audit.audit(*args)
        assert not (out / "e_runs_report.json").exists() and not (out / "split-100.json").exists()
        assert json.loads((out / "training_events.jsonl").read_text().splitlines()[-1])["event"] == "audit_failed"
    else:
        report = audit.audit(*args)
        assert report["input_hashes_unchanged"] and not report["model_trained"]
        assert audit.file_sha256(out / "split-100.json") == report["completed_partitions"][0]["report_sha256"]
    with pytest.raises(ValueError, match="new directory"):
        audit.audit(*args)
