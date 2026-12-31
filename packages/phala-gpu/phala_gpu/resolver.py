# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik
#
"""
Backend resolver and recommendation engine (Draft 0.2 / M31).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from phala_gpu.registry import (
    ALLOWLISTED_PACKAGES,
    BackendEntry,
    PLANNED_BACKENDS,
    discover_registry,
)


@dataclass(frozen=True)
class ResolutionResult:
    """
    Structured outcome of backend resolution.
    """

    status: str  # "compatible" | "incompatible" | "runtime_missing" | "planned" | "error"
    backend: str | None
    package_name: str | None
    installed: bool
    reason_code: str
    reasons: tuple[str, ...] = field(default_factory=tuple)


def _has_real_vulkan_device(devices: list[dict[str, Any]]) -> bool:
    for dev in devices:
        if "vulkan" not in dev.get("available_backends", []):
            continue
        name = str(dev.get("name", "")).lower()
        if "llvmpipe" in name or "lavapipe" in name:
            continue
        return True
    return False


def resolve_backend(
    devices: list[dict[str, Any]],
    *,
    requested_backend: str | None = None,
    registry: dict[str, BackendEntry] | None = None,
    os_name: str = "linux",
) -> ResolutionResult:
    """
    Recommend or validate a backend against detected hardware and registry.
    Does not install anything or fall back silently to CPU.
    """
    reg = discover_registry() if registry is None else registry

    if requested_backend is not None:
        bid = requested_backend.strip().lower()
        if bid in PLANNED_BACKENDS:
            return ResolutionResult(
                status="planned",
                backend=bid,
                package_name=None,
                installed=False,
                reason_code="BACKEND_PLANNED_NOT_SHIPPED",
                reasons=(f"Backend '{bid}' is planned and not shipped in this release.",),
            )
        if bid not in ALLOWLISTED_PACKAGES:
            return ResolutionResult(
                status="error",
                backend=bid,
                package_name=None,
                installed=False,
                reason_code="UNKNOWN_BACKEND",
                reasons=(f"Backend '{bid}' is not in the allowlisted registry.",),
            )

        entry = reg.get(bid)
        if entry is not None and entry.status == "error":
            return ResolutionResult(
                status="error",
                backend=bid,
                package_name=entry.package_name,
                installed=entry.installed,
                reason_code=entry.reason_code or "REGISTRY_ERROR",
                reasons=(f"Registry error for '{bid}': {entry.reason_code}.",),
            )

        if bid == "vulkan":
            if not _has_real_vulkan_device(devices):
                return ResolutionResult(
                    status="incompatible",
                    backend="vulkan",
                    package_name=ALLOWLISTED_PACKAGES["vulkan"],
                    installed=bool(entry and entry.installed),
                    reason_code="NO_VULKAN_GPU",
                    reasons=("No hardware Vulkan GPU device was detected.",),
                )
            installed = bool(entry and entry.installed)
            reasons = [f"Hardware Vulkan GPU detected (os={os_name})."]
            if installed:
                reasons.append(f"Package '{ALLOWLISTED_PACKAGES['vulkan']}' is installed.")
            else:
                reasons.append(
                    f"Package '{ALLOWLISTED_PACKAGES['vulkan']}' is not installed yet."
                )
            return ResolutionResult(
                status="compatible",
                backend="vulkan",
                package_name=ALLOWLISTED_PACKAGES["vulkan"],
                installed=installed,
                reason_code="VULKAN_READY" if installed else "VULKAN_GPU_DETECTED",
                reasons=tuple(reasons),
            )

    # Automatic selection: only Vulkan is shipped in the initial phase.
    vk_entry = reg.get("vulkan")
    if vk_entry is not None and vk_entry.status == "error":
        return ResolutionResult(
            status="error",
            backend="vulkan",
            package_name=vk_entry.package_name,
            installed=vk_entry.installed,
            reason_code=vk_entry.reason_code or "REGISTRY_ERROR",
            reasons=(f"Registry error for 'vulkan': {vk_entry.reason_code}.",),
        )

    if _has_real_vulkan_device(devices):
        installed = bool(vk_entry and vk_entry.installed)
        reasons = [f"Hardware Vulkan GPU detected (os={os_name})."]
        reasons.append(
            "Vulkan backend package is installed."
            if installed
            else f"Install '{ALLOWLISTED_PACKAGES['vulkan']}' via 'phala gpu setup'."
        )
        return ResolutionResult(
            status="compatible",
            backend="vulkan",
            package_name=ALLOWLISTED_PACKAGES["vulkan"],
            installed=installed,
            reason_code="VULKAN_READY" if installed else "VULKAN_GPU_DETECTED",
            reasons=tuple(reasons),
        )

    return ResolutionResult(
        status="incompatible",
        backend=None,
        package_name=None,
        installed=False,
        reason_code="NO_COMPATIBLE_GPU",
        reasons=("No compatible hardware GPU detected for shipped backends (vulkan).",),
    )

