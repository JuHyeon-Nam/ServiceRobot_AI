"""Versioned offline two-head diagnosis scores and verified native model bundles."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np


def hierarchy_spec(names: list[str]) -> dict:
    if (not isinstance(names, list) or not 3 <= len(names) <= 256 or "정상" not in names
            or any(not isinstance(n, str) or not n.strip() or n != n.strip() for n in names)
            or len(set(names)) != len(names)):
        raise ValueError("hierarchy requires unique ordered class names including normal")
    normal = names.index("정상")
    faults = [i for i in range(len(names)) if i != normal]
    return {"schema": "servicerobot.diagnosis.hierarchy_contract.v1", "class_order": list(names),
            "normal_index": normal, "binary_class_order": ["정상", "고장"],
            "fault_local_to_global": faults, "fault_class_order": [names[i] for i in faults],
            "fusion": "soft_joint_product", "decision": "argmax_original_class_order",
            "input_features": 249, "feature_policy": "full_numeric",
            "window_contract": "30_observations_before_target_context_at_target",
            "score_semantics": "uncalibrated_weighted_head_joint_scores",
            "calibration_fitted": False, "serving_contract_modified": False}


def validate_spec(spec: dict) -> None:
    if not isinstance(spec, dict) or spec != hierarchy_spec(spec.get("class_order")):
        raise ValueError("hierarchy specification differs from its versioned contract")


def head_targets(labels, spec: dict):
    validate_spec(spec)
    labels = np.asarray(labels)
    if (labels.ndim != 1 or not len(labels) or labels.dtype.kind not in "iu"
            or (labels < 0).any() or (labels >= len(spec["class_order"])).any()):
        raise ValueError("head targets require valid integer global labels")
    binary = (labels != spec["normal_index"]).astype(np.int32)
    fault_rows = np.flatnonzero(binary)
    local = np.full(len(spec["class_order"]), -1, dtype=np.int32)
    local[spec["fault_local_to_global"]] = np.arange(len(spec["fault_class_order"]))
    return binary, fault_rows, local[labels[fault_rows]]


def compose_scores(binary, fault_types, spec: dict) -> np.ndarray:
    validate_spec(spec)
    binary, fault_types = np.asarray(binary, dtype=float), np.asarray(fault_types, dtype=float)
    if (binary.ndim != 2 or binary.shape[1] != 2 or not len(binary)
            or fault_types.shape != (len(binary), len(spec["fault_class_order"]))):
        raise ValueError("hierarchy head score shapes differ from the declared class order")
    for matrix in (binary, fault_types):
        if (not np.isfinite(matrix).all() or (matrix < 0).any() or (matrix > 1).any()
                or not np.allclose(matrix.sum(axis=1), 1, atol=1e-6, rtol=0)):
            raise ValueError("head scores must be finite nonnegative normalized rows")
    scores = np.empty((len(binary), len(spec["class_order"])), dtype=float)
    scores[:, spec["normal_index"]] = 1 - binary[:, 1]
    scores[:, spec["fault_local_to_global"]] = binary[:, 1, None] * fault_types
    return scores


def load_bundle(path: Path) -> dict:
    """Load only same-directory hash-verified candidate models; never a serving model."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "servicerobot.diagnosis.hierarchy_bundle.v1":
        raise ValueError("unknown hierarchy bundle schema")
    spec = manifest["contract"]
    validate_spec(spec)
    if set(manifest.get("models", {})) != {"binary", "fault_type"}:
        raise ValueError("hierarchy bundle must contain exactly two named heads")
    models = {}
    for role, expected_classes in (("binary", 1), ("fault_type", len(spec["fault_class_order"]))):
        info = manifest["models"][role]
        expected_order = spec["binary_class_order"] if role == "binary" else spec["fault_class_order"]
        if (info.get("role") != role or info.get("class_order") != expected_order
                or isinstance(info.get("actual_iterations"), bool) or not isinstance(info.get("actual_iterations"), int)):
            raise ValueError("bundle head class order/role/iteration metadata differs")
        filename = info["model_file"]
        if (not isinstance(filename, str) or Path(filename).name != filename or not filename.endswith(".lgb.txt")
                or (path.parent / filename).is_symlink()):
            raise ValueError("bundle models must be regular same-directory native model files")
        payload = (path.parent / filename).read_bytes()
        if hashlib.sha256(payload).hexdigest() != info["model_sha256"]:
            raise ValueError("hierarchy model hash differs from the bundle")
        model = lgb.Booster(model_str=payload.decode("utf-8"))
        native = model.dump_model()
        objective = "binary" if role == "binary" else "multiclass"
        if (model.num_feature() != 249 or model.num_model_per_iteration() != expected_classes
                or model.current_iteration() != info["actual_iterations"]
                or not 1 <= info["actual_iterations"] <= 80
                or native["objective"].split()[0] != objective
                or any(v.get("values") for v in native["feature_infos"].values())):
            raise ValueError("native hierarchy head dimensions/iterations differ from the contract")
        models[role] = model
    return {"contract": spec, "models": models}


def predict_bundle(bundle: dict, features) -> np.ndarray:
    matrix = np.asarray(features)
    if (matrix.ndim != 2 or matrix.shape[1] != 249 or matrix.dtype != np.float32
            or not len(matrix) or not np.isfinite(matrix).all()):
        raise ValueError("hierarchy prediction requires finite float32 (n, 249) features")
    fault = bundle["models"]["binary"].predict(matrix, num_threads=2)
    types = bundle["models"]["fault_type"].predict(matrix, num_threads=2)
    return compose_scores(np.column_stack([1 - fault, fault]), types, bundle["contract"])
