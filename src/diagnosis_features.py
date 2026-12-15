"""Named offline feature ablations; never change the serving feature contract."""
from __future__ import annotations

import numpy as np

from diagnosis_evaluation import class_support_audit
from pdm_runtime import FEATURE_BATCH_ROWS, MODEL_DYN_IDX

DYNAMIC_FIELDS = ["batteryLevel", "speed", "x", "y", "degree", "collision", "obstacle"]
CONTEXT_FIELDS = ["isOffline", "nowCharging", "emergencyStop", "batteryUse",
                  "batteryCycleCount", "distance", "crowd", "deviceType", "mainState"]
USAGE_FIELDS = ("batteryUse", "batteryCycleCount", "distance")
FEATURE_POLICIES = ("full", "without_usage_context")
# Kept out of the generic ablation grid: only the fixed paired runner uses this policy.
CENTERED_HISTORY = "window_centered_history"


def feature_names(metadata: dict) -> list[str]:
    if (metadata.get("dyn") != DYNAMIC_FIELDS or metadata.get("stat") != CONTEXT_FIELDS
            or MODEL_DYN_IDX != [0, 1, 4, 5, 6]):
        raise ValueError("feature layout differs from the declared 249-feature contract")
    sensors = [DYNAMIC_FIELDS[i] for i in MODEL_DYN_IDX]
    names = [f"history.{t:02d}.{name}" for t in range(30) for name in sensors]
    names += [f"{stat}.{name}" for stat in ("mean", "std", "delta") for name in sensors]
    names += [f"fft.{frequency:02d}.{name}" for frequency in range(15) for name in sensors]
    return names + [f"context.{name}" for name in CONTEXT_FIELDS]


def feature_policy_spec(metadata: dict, policy: str) -> dict:
    if policy not in (*FEATURE_POLICIES, CENTERED_HISTORY):
        raise ValueError("unknown offline feature policy")
    names = feature_names(metadata)
    if policy == CENTERED_HISTORY:
        return {"schema": "servicerobot.diagnosis.window_centered_history.v1",
                "policy": policy, "operation": "subtract_same_row_sensor_means",
                "input_features": 249, "output_features": 249, "dtype": "float32",
                "history_shape": [30, 5], "order": "time_then_sensor",
                "sensors": [DYNAMIC_FIELDS[i] for i in MODEL_DYN_IDX],
                "mean_indices": list(range(150, 155)), "unchanged_slice": [150, 249],
                "masked_indices": [], "statistics_fitted": False, "uses_labels": False,
                "serving_contract_modified": False, "requires_same_policy_at_inference": True,
                "units_verified": False}
    masked = [] if policy == "full" else [names.index(f"context.{name}") for name in USAGE_FIELDS]
    return {"policy": policy, "input_features": 249, "output_features": 249,
            "operation": "identity" if not masked else "constant_zero_mask",
            "masked_indices": masked, "masked_names": [names[i] for i in masked],
            "statistics_fitted": False, "uses_labels": False,
            "serving_contract_modified": False,
            "raw_paths": {name: f"deviceData.totalOperationData.{name}" for name in USAGE_FIELDS},
            "units_verified": False}


def apply_feature_policy(features: np.ndarray, spec: dict) -> np.ndarray:
    if (not isinstance(features, np.ndarray) or features.ndim != 2
            or features.shape[1] != 249 or features.dtype != np.float32):
        raise ValueError("offline policies require a finite float32 (n, 249) matrix")
    if not isinstance(spec, dict):
        raise ValueError("expected a feature policy specification")
    expected = feature_policy_spec({"dyn": DYNAMIC_FIELDS, "stat": CONTEXT_FIELDS}, spec.get("policy"))
    if spec != expected:
        raise ValueError("feature policy specification does not match its named contract")
    for start in range(0, len(features), FEATURE_BATCH_ROWS):
        if not np.isfinite(features[start:start + FEATURE_BATCH_ROWS]).all():
            raise ValueError("offline policies require a finite float32 (n, 249) matrix")
    if spec["policy"] == CENTERED_HISTORY:
        result = features.copy(order="C")
        for start in range(0, len(result), FEATURE_BATCH_ROWS):
            batch = result[start:start + FEATURE_BATCH_ROWS]
            history = batch[:, :150].reshape(len(batch), 30, 5)
            with np.errstate(over="ignore", invalid="ignore"):
                history -= batch[:, None, 150:155]
            if not np.isfinite(history).all():
                raise ValueError("centered history is not finite in float32")
        return result
    if not spec["masked_indices"]:
        return features
    result = features.copy()
    result[:, spec["masked_indices"]] = 0
    return result


def context_review(contexts, labels, groups, fit, names, metadata, focus="E-INF-E") -> dict:
    """Descriptive robot summaries; ranges use fit rows only, never tune a transform."""
    feature_names(metadata)
    contexts, labels, groups, fit = map(np.asarray, (contexts, labels, groups, fit))
    if (contexts.shape != (len(labels), 9) or contexts.dtype.kind not in "iuf"
            or not np.isfinite(contexts).all() or groups.shape != labels.shape
            or labels.ndim != 1 or labels.dtype.kind not in "iu"
            or (labels < 0).any() or (labels >= len(names)).any()
            or groups.dtype.kind not in "US" or not len(labels)):
        raise ValueError("context review needs finite aligned context/label/robot arrays")
    if (fit.ndim != 1 or fit.dtype.kind not in "iu" or not len(fit)
            or (fit < 0).any() or (fit >= len(labels)).any() or len(np.unique(fit)) != len(fit)):
        raise ValueError("fit rows must be unique valid integer indices")
    if focus not in names or focus == "정상" or "정상" not in names:
        raise ValueError("focus and normal classes must be declared")
    class_support_audit(labels, groups, names)
    fit_mask = np.zeros(len(labels), dtype=bool)
    fit_mask[fit] = True
    if set(groups[fit_mask]) & set(groups[~fit_mask]):
        raise ValueError("context review requires a robot-disjoint split")
    columns = [CONTEXT_FIELDS.index(name) for name in USAGE_FIELDS]
    bounds = {name: {"min": float(contexts[fit, col].min()), "max": float(contexts[fit, col].max())}
              for name, col in zip(USAGE_FIELDS, columns)}
    robots = []
    for robot in sorted(set(groups)):
        mask = groups == robot
        classes = {}
        for name in ("정상", focus):
            selected = mask & (labels == names.index(name))
            summaries = {}
            for field, col in zip(USAGE_FIELDS, columns):
                values = contexts[selected, col]
                if not len(values):
                    summaries[field] = None
                    continue
                q = np.quantile(values, [0, .25, .5, .75, 1])
                summaries[field] = {"min": float(q[0]), "q25": float(q[1]), "median": float(q[2]),
                                    "q75": float(q[3]), "max": float(q[4]),
                                    "outside_fit_range_rows": int(np.count_nonzero(
                                        (values < bounds[field]["min"]) | (values > bounds[field]["max"])))}
            states, counts = np.unique(contexts[selected, CONTEXT_FIELDS.index("mainState")], return_counts=True)
            classes[name] = {"rows": int(selected.sum()), "usage": summaries,
                             "mainstate_encoded_counts": {str(float(s)): int(c) for s, c in zip(states, counts)}}
        robots.append({"asset": str(robot), "split": "fit" if fit_mask[mask].all() else "holdout",
                       "classes": classes})
    return {"schema": "servicerobot.diagnosis.context_review.v1", "focus_class": focus,
            "mainstate_encoding": metadata.get("mainstate_map", {}),
            "fit_range_source": "all_fit_windows_only", "fit_bounds": bounds, "per_asset": robots,
            "normalization_fitted": False, "feature_policy_selected_from_this_review": False,
            "causal_claim": False, "units_verified": False,
            "limitations": ["overlapping_windows_not_independent_events", "descriptive_not_shortcut_proof",
                            "target_time_context_not_future_sensor_forecast"]}
