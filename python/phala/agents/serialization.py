# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""Checkpoint serialization utilities (JSON metadata + NumPy `.npz`) for Phala agents."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np

CHECKPOINT_FORMAT_VERSION = 1


def _resolve_npz_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.suffix == ".npz" else p.with_suffix(".npz")


def _serialize_config(config: Any) -> dict[str, Any]:
    if dataclasses.is_dataclass(config) and not isinstance(config, type):
        return dataclasses.asdict(config)
    if isinstance(config, dict):
        return dict(config)
    raise TypeError(f"Unsupported config type for serialization: {type(config).__name__}")


def extract_network_weights(net: Any) -> dict[str, np.ndarray]:
    """Snapshot all parameter tensors from a `phala.nn.MLP` as contiguous float64 arrays."""
    weights: dict[str, np.ndarray] = {}
    for idx, param in enumerate(net.parameters()):
        weights[f"p{idx}"] = np.array(param.numpy(), dtype=np.float64, copy=True)
    return weights


def restore_network_weights(net: Any, weights: dict[str, np.ndarray]) -> None:
    """Copy saved arrays back into a `phala.nn.MLP`'s parameter tensors in place."""
    params = list(net.parameters())
    if len(params) != len(weights):
        raise ValueError(
            f"Parameter count mismatch: model has {len(params)}, checkpoint has {len(weights)}."
        )
    for idx, param in enumerate(params):
        key = f"p{idx}"
        if key not in weights:
            raise ValueError(f"Missing parameter '{key}' in checkpoint.")
        src = np.ascontiguousarray(weights[key], dtype=np.float64)
        dst = param.numpy()
        if dst.shape != src.shape:
            raise ValueError(
                f"Shape mismatch for '{key}': model expects {dst.shape}, checkpoint has {src.shape}."
            )
        param.copy_from_numpy(src)


def save_checkpoint(
    path: str | Path,
    *,
    agent_type: str,
    state_dim: int,
    num_actions: int,
    config: Any,
    networks: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a portable `.npz` checkpoint with JSON metadata and named network weights."""
    out_path = _resolve_npz_path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    metadata: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "agent_type": agent_type,
        "state_dim": int(state_dim),
        "num_actions": int(num_actions),
        "config": _serialize_config(config),
        "networks": list(networks.keys()),
        "extra": extra or {},
    }

    arrays: dict[str, np.ndarray] = {
        "__metadata__": np.array(json.dumps(metadata), dtype=np.str_),
    }
    for net_name, net in networks.items():
        for p_key, arr in extract_network_weights(net).items():
            arrays[f"{net_name}.{p_key}"] = arr

    np.savez_compressed(out_path, **arrays)
    return out_path


def load_checkpoint(
    path: str | Path,
    *,
    expected_agent_type: str | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    """Load and validate metadata + per-network weight dictionaries from a `.npz` checkpoint."""
    in_path = _resolve_npz_path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {in_path}")

    with np.load(in_path, allow_pickle=False) as data:
        if "__metadata__" not in data.files:
            raise ValueError(f"Invalid Phala checkpoint (missing __metadata__): {in_path}")
        metadata = json.loads(str(data["__metadata__"].item()))

        if metadata.get("format_version") != CHECKPOINT_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported checkpoint format_version: {metadata.get('format_version')}"
            )
        if expected_agent_type is not None and metadata.get("agent_type") != expected_agent_type:
            raise ValueError(
                f"Expected agent_type '{expected_agent_type}', got '{metadata.get('agent_type')}'."
            )

        networks: dict[str, dict[str, np.ndarray]] = {
            name: {} for name in metadata.get("networks", [])
        }
        for key in data.files:
            if key == "__metadata__":
                continue
            net_name, p_key = key.split(".", 1)
            networks.setdefault(net_name, {})[p_key] = np.array(data[key], copy=True)

    return metadata, networks

