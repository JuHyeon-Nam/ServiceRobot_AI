"""Read-only model replay on paired Training holdouts. No fitting or threshold choice."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np

from benchmark_centered import POLICIES, SPLIT_SEEDS, _read, array_hash, spec_hash
from benchmark_diagnosis import write_json
from diagnosis_evaluation import asset_holdout
from diagnosis_features import CENTERED_HISTORY, feature_policy_spec
from pdm_runtime import make_feature_matrix
from train_diagnosis import ROOT, file_sha256, load_dataset


def transitions(y, full, centered, names):
    """The two confusion matrices are the marginals of this paired count cube."""
    arrays = [np.asarray(a) for a in (y, full, centered)]
    n = len(names)
    if (not names or len(set(names)) != n or "정상" not in names or arrays[0].ndim != 1
            or not arrays[0].size or any(a.shape != arrays[0].shape or a.dtype.kind not in "iu"
                or a.min() < 0 or a.max() >= n for a in arrays)):
        raise ValueError("paired transitions require aligned in-range integer classes")
    cube = np.zeros((n, n, n), dtype=np.int64)
    np.add.at(cube, tuple(arrays), 1)
    normal = names.index("정상")
    rows = {}
    for i, name in enumerate(names):
        cm = cube[i]
        rows[name] = {"support": int(cm.sum()), "same_prediction": int(np.trace(cm)),
                      "corrected_type": int(cm[:, i].sum() - cm[i, i]),
                      "lost_correct_type": int(cm[i].sum() - cm[i, i]),
                      "changed_to_normal": int(cm[:, normal].sum() - cm[normal, normal]),
                      "changed_from_normal": int(cm[normal].sum() - cm[normal, normal]),
                      "changed_predictions": [
                          {"from": names[a], "to": names[b], "rows": int(cm[a, b])}
                          for a, b in zip(*np.nonzero(cm)) if a != b]}
    return rows, cube.sum(2), cube.sum(1)


def _replay(folder, row, policy, metadata, data, held, names):
    spec = feature_policy_spec(metadata, policy)
    path = folder / f"{policy}.lgb.txt"
    manifest = folder / f"{policy}.json"
    if (folder.is_symlink() or manifest.is_symlink() or path.is_symlink()
            or row["feature_policy"] != spec or row["feature_policy_sha256"] != spec_hash(spec)
            or row["model_file"] != path.name or row["class_order"] != names
            or file_sha256(manifest) != row["manifest_sha256"]
            or any(row[k] != v for k, v in _read(manifest).items()) or file_sha256(path) != row["model_sha256"]):
        raise ValueError("model, policy or manifest mismatch")
    model = lgb.Booster(model_file=str(path))
    if (model.num_feature() != 249 or model.num_model_per_iteration() != len(names)
            or model.current_iteration() != row["actual_iterations"]):
        raise ValueError("wrong native dimensions or iteration count")
    predictions = np.empty(len(held), dtype=np.int32)
    for start in range(0, len(held), 4096):
        batch = held[start:start + 4096]
        features = make_feature_matrix(data["X"][batch], data["S"][batch])
        if policy == CENTERED_HISTORY:
            # Cross-check the training reshape via independent strided sensor slices.
            for s in range(5):
                features[:, s:150:5] -= features[:, 150 + s, None]
        scores = model.predict(features, num_threads=2)
        if scores.shape != (len(batch), len(names)) or not np.isfinite(scores).all():
            raise ValueError("invalid replay scores")
        predictions[start:start + len(batch)] = scores.argmax(1)
    return predictions


def audit(data_dir: Path, folder: Path, output: Path):
    if (output.suffix != ".json" or output.exists() or output.is_symlink()
            or any(p.is_symlink() for p in output.absolute().parents)
            or any(root.resolve() in output.resolve().parents for root in (data_dir, ROOT / "data/processed"))):
        raise ValueError("expected a new separate JSON audit path")
    source = folder / "centered_report.json"
    report_hash = file_sha256(source)
    report = _read(source)
    plan = report["plan"]
    inputs = {"dataset_metadata": data_dir / "enhanced_meta.json", "training_windows": data_dir / "enhanced_train.npz",
              "pdm_runtime.py": ROOT / "src/pdm_runtime.py", "diagnosis_features.py": ROOT / "src/diagnosis_features.py",
              "diagnosis_evaluation.py": ROOT / "src/diagnosis_evaluation.py", "train_diagnosis.py": ROOT / "src/train_diagnosis.py"}
    if (report.get("schema") != "servicerobot.diagnosis.centered_report.v1"
            or plan != _read(folder / "run_plan.json") or not report.get("input_hashes_unchanged")
            or report.get("diagnostic_only") is not True or report.get("completed_fits") != 4
            or report.get("official_validation_evaluated") is not False
            or report.get("operating_model_evaluated") is not False
            or [p["split_seed"] for p in report["completed_partitions"]] != list(SPLIT_SEEDS)
            or any(file_sha256(p) != plan["lineage_sha256"][k] for k, p in inputs.items())):
        raise ValueError("mismatched Training inputs or centered report")
    metadata = _read(inputs["dataset_metadata"])
    names = sorted(metadata["err_map"], key=metadata["err_map"].get)
    data = load_dataset(inputs["training_windows"], with_features=False)
    partitions = []
    for part in report["completed_partitions"]:
        seed = part["split_seed"]
        child = folder / f"split-{seed}"
        path = child / "centered_partition.json"
        if path.is_symlink() or child.is_symlink() or file_sha256(path) != part["report_sha256"]:
            raise ValueError("invalid centered partition")
        saved = _read(path)
        fit, held = asset_holdout(data["y"], data["groups"], seed, require_all_classes=True)
        if (saved["split"]["split_seed"] != seed or array_hash(fit) != saved["split"]["fit_index_sha256"]
                or array_hash(held) != saved["split"]["holdout_index_sha256"]
                or saved["split"] not in plan["partitions"] or len(saved["experiments"]) != 2):
            raise ValueError("replay must use the same Training indices")
        rows = saved["experiments"]
        pair = [_replay(child, row, policy, metadata, data, held, names) for row, policy in zip(rows, POLICIES)]
        y, groups = data["y"][held], data["groups"][held]
        table, *marginals = transitions(y, *pair, names)
        by_robot = {}
        for robot in np.unique(groups):
            mask = groups == robot
            block, *robot_counts = transitions(y[mask], pair[0][mask], pair[1][mask], names)
            by_robot[str(robot)] = block
            for row, matrix in zip(rows, robot_counts):
                saved_counts = row["holdout_metrics"]["asset_error_analysis"]["per_asset"][robot]["confusion_matrix"]
                if matrix.tolist() != saved_counts:
                    raise ValueError("per-robot replay counts differ")
        for row, matrix in zip(rows, marginals):
            if matrix.tolist() != row["holdout_metrics"]["confusion_matrix"]:
                raise ValueError("replay counts differ")
        partitions.append({"split_seed": seed, "rows": len(held), "holdout_index_sha256": array_hash(held),
                           "model_sha256": {key: r["model_sha256"] for key, r in zip(POLICIES, rows)},
                           "per_actual_class": table, "per_robot": by_robot, "all_marginals_match": True})
    if file_sha256(source) != report_hash or any(file_sha256(p) != plan["lineage_sha256"][k] for k, p in inputs.items()):
        raise ValueError("audit inputs changed")
    result = {"schema": "servicerobot.diagnosis.centered_transitions.v1", "source_sha256": report_hash,
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "audit_sha256": file_sha256(Path(__file__)),
              "from_policy": POLICIES[0], "to_policy": POLICIES[1], "data_kind": plan["data_kind"],
              "unit": "paired_training_holdout_windows", "additional_fits": 0,
              "independent_evaluation": False, "automatic_promotion": False, "partitions": partitions}
    write_json(output, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    audit(**vars(parser.parse_args()))
