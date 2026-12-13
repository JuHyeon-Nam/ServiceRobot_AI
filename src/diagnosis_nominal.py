"""Explicit offline nominal context handling without changing feature values."""
from __future__ import annotations

import numpy as np

from diagnosis_features import feature_names

CONTEXT_ENCODINGS = ("numeric", "nominal_context")
NOMINAL_FIELDS = {"deviceType": "devtype_map", "mainState": "mainstate_map"}


def context_encoding_spec(metadata: dict, encoding: str) -> dict:
    if encoding not in CONTEXT_ENCODINGS:
        raise ValueError("unknown context encoding")
    names = feature_names(metadata)
    mappings = {}
    if encoding == "nominal_context":
        for field, key in NOMINAL_FIELDS.items():
            mapping = metadata.get(key)
            if (not isinstance(mapping, dict) or not 1 <= len(mapping) <= 256
                    or any(not isinstance(k, str) or not k.strip() for k in mapping)
                    or any(isinstance(v, bool) or not isinstance(v, int) for v in mapping.values())
                    or sorted(mapping.values()) != list(range(len(mapping)))):
                raise ValueError("nominal maps need 1..256 contiguous nonnegative integer codes")
            mappings[field] = dict(mapping)
    indices = [names.index(f"context.{field}") for field in mappings]
    return {"encoding": encoding, "categorical_indices": indices,
            "categorical_names": [names[i] for i in indices], "frozen_mappings": mappings,
            "input_features": 249, "feature_values_modified": False,
            "vocabulary_fitted": False, "uses_labels": False,
            "prediction_policy": "unchanged_codes_native_lightgbm_no_reencoding",
            "serving_contract_modified": False}


def nominal_review(contexts, fit, holdout, metadata: dict) -> dict:
    """Validate codes, then describe fit coverage without learning a new vocabulary."""
    spec = context_encoding_spec(metadata, "nominal_context")
    contexts, fit, holdout = map(np.asarray, (contexts, fit, holdout))
    if contexts.ndim != 2 or contexts.shape[1] != 9 or contexts.dtype.kind not in "iuf":
        raise ValueError("nominal review requires numeric (n, 9) contexts")
    for rows in (fit, holdout):
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows)
                or (rows < 0).any() or (rows >= len(contexts)).any()):
            raise ValueError("nominal review needs nonempty valid integer partition indices")
    if not np.array_equal(np.sort(np.concatenate([fit, holdout])), np.arange(len(contexts))):
        raise ValueError("fit and holdout must partition all context rows exactly once")
    fields = {}
    for field, mapping in spec["frozen_mappings"].items():
        values = contexts[:, metadata["stat"].index(field)]
        allowed = np.array(list(mapping.values()), dtype=np.int32)
        if (not np.isfinite(values).all() or not np.isin(values, allowed).all()
                or not np.equal(values, np.floor(values)).all()):
            raise ValueError("nominal values must be exact integer codes in the frozen metadata")
        fit_codes, fit_counts = np.unique(values[fit].astype(np.int32), return_counts=True)
        held_codes, held_counts = np.unique(values[holdout].astype(np.int32), return_counts=True)
        unseen = ~np.isin(held_codes, fit_codes)
        fields[field] = {"fit_code_rows": {str(int(c)): int(n) for c, n in zip(fit_codes, fit_counts)},
                         "holdout_code_rows": {str(int(c)): int(n) for c, n in zip(held_codes, held_counts)},
                         "holdout_codes_absent_from_fit": held_codes[unseen].tolist(),
                         "holdout_rows_with_codes_absent_from_fit": int(held_counts[unseen].sum())}
    return {"schema": "servicerobot.diagnosis.nominal_review.v1", "fields": fields,
            "fit_vocabulary_source": "fit_rows_only_descriptive_not_transform_fitting",
            "frozen_mapping_source": "dataset_metadata_not_rebuilt", "uses_labels": False,
            "vocabulary_or_normalization_fitted": False, "unseen_codes_remapped": False,
            "limitations": ["legacy_frozen_vocabulary_provenance_unchanged",
                            "unseen_category_behavior_delegated_to_native_lightgbm"]}
