"""Strict, trainer-independent loading for FastWAM scientific weights.

This module deliberately separates an evaluation weights checkpoint from a
full training state. It supports both the current versioned scientific
weights schema and historical FastWAM ``.pt`` weights files, but it never
accepts optimizer / scheduler / trainer continuation state.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


SCIENTIFIC_WEIGHTS_SCHEMA = "fastwam-scientific-weights-v1"
_TRAINING_ONLY_KEYS = frozenset(
    {
        "optimizer",
        "optimizer_state_dict",
        "scheduler",
        "scheduler_state_dict",
        "scaler",
        "grad_scaler",
        "trainer_state",
        "rng_state",
        "sampler_state",
    }
)


def _component_contract(model: torch.nn.Module) -> dict[str, tuple[torch.nn.Module | None, bool]]:
    return {
        "mot": (getattr(model, "mot", None), True),
        "proprio_encoder": (getattr(model, "proprio_encoder", None), False),
        "action_source_builder": (getattr(model, "action_source_builder", None), False),
        "action_autoencoder": (getattr(model, "action_autoencoder", None), False),
    }


def load_inference_weights(
    model: torch.nn.Module,
    path: str | Path,
    *,
    allow_historical_weights: bool = True,
) -> dict[str, Any]:
    """Load an evaluation artifact with exact inference-component coverage."""

    checkpoint = Path(path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    payload = model.load_checkpoint(str(checkpoint), optimizer=None)
    if not isinstance(payload, dict):
        raise TypeError(f"Weights payload must be a mapping, got {type(payload)}")

    schema = payload.get("checkpoint_schema")
    canonical = schema == SCIENTIFIC_WEIGHTS_SCHEMA
    if schema is not None and not canonical:
        raise ValueError(f"Unsupported scientific weights schema: {schema!r}")
    if not canonical and not allow_historical_weights:
        raise ValueError("Historical unversioned weights are disabled for this loader call.")
    if canonical and payload.get("checkpoint_kind") != "weights_only":
        raise ValueError(
            "Evaluation requires checkpoint_kind='weights_only'; "
            f"got {payload.get('checkpoint_kind')!r}."
        )

    training_keys = sorted(_TRAINING_ONLY_KEYS.intersection(payload))
    if training_keys:
        raise ValueError(
            "Evaluation weights contain forbidden training-continuation state: "
            f"{training_keys}"
        )

    components: dict[str, dict[str, Any]] = {}
    missing_components: list[str] = []
    unexpected_components: list[str] = []
    for name, (module, always_required) in _component_contract(model).items():
        required = always_required or module is not None
        saved = payload.get(name)
        if required and not isinstance(saved, dict):
            missing_components.append(name)
            continue
        if module is None and isinstance(saved, dict):
            unexpected_components.append(name)
            continue
        if module is None:
            components[name] = {
                "required": False,
                "model_keys": 0,
                "checkpoint_keys": 0,
                "missing_keys": [],
                "unexpected_keys": [],
            }
            continue

        model_keys = set(module.state_dict())
        checkpoint_keys = set(saved)
        missing = sorted(model_keys - checkpoint_keys)
        unexpected = sorted(checkpoint_keys - model_keys)
        components[name] = {
            "required": True,
            "model_keys": len(model_keys),
            "checkpoint_keys": len(checkpoint_keys),
            "missing_keys": missing,
            "unexpected_keys": unexpected,
        }
        if missing:
            missing_components.append(name)
        if unexpected:
            unexpected_components.append(name)

    if missing_components or unexpected_components:
        raise RuntimeError(
            "Strict inference-component coverage failed: "
            f"missing_components={sorted(set(missing_components))}, "
            f"unexpected_components={sorted(set(unexpected_components))}, "
            f"details={components}"
        )

    return {
        "path": str(checkpoint),
        "experiment_family": payload.get("metadata", {}).get("experiment_family"),
        "schema": schema or "historical-fastwam-weights",
        "checkpoint_kind": payload.get("checkpoint_kind", "weights_only"),
        "step": payload.get("step"),
        "components": components,
        "training_state_keys": training_keys,
        "action_representation": payload.get("action_representation"),
        "action_source_mode": payload.get("action_source_mode"),
        "action_conditioning": payload.get("action_conditioning"),
        "ema_present": any(str(key).lower().startswith("ema") for key in payload),
        "strict": True,
    }
