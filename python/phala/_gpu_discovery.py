# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""
Stdlib-only GPU discovery and metadata helpers (M29 foundation).
Hardware probing (PCI/sysfs, Vulkan loader) is intentionally deferred to M30.
"""

from __future__ import annotations

from importlib import metadata
from typing import Any

SCHEMA_VERSION = 1
ENTRY_POINT_GROUP = "phala.gpu_backends"
INITIAL_BACKENDS: tuple[str, ...] = ("vulkan",)
PLANNED_BACKENDS: tuple[str, ...] = ("cuda", "hip", "sycl")
ALL_BACKENDS: tuple[str, ...] = INITIAL_BACKENDS + PLANNED_BACKENDS

BACKEND_PACKAGES: dict[str, str] = {
    "vulkan": "phala-backend-vulkan",
}


def get_phala_version() -> str:
    """
    Return installed phala version without importing optional extras.
    """
    try:
        return metadata.version("phala")
    except metadata.PackageNotFoundError:
        return "0.0.0+unknown"


def get_installed_package_version(package_name: str) -> str | None:
    """
    Return distribution version if installed, else None.
    """
    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return None


def has_gpu_extra() -> bool:
    """
    Return True when the optional `phala-gpu` distribution is installed.
    """
    return get_installed_package_version("phala-gpu") is not None


def _discover_entry_points() -> dict[str, list[metadata.EntryPoint]]:
    """
    Enumerate `phala.gpu_backends` entry points lazily (never calls load()).
    """
    grouped: dict[str, list[metadata.EntryPoint]] = {}
    for ep in metadata.entry_points(group=ENTRY_POINT_GROUP):
        grouped.setdefault(ep.name.lower(), []).append(ep)
    return grouped


def detect_devices() -> list[dict[str, Any]]:
    """
    Read-only device enumeration stub (implemented in M30).
    """
    return []


def list_backends() -> list[dict[str, Any]]:
    """
    Return backend registry status using distribution metadata only.
    """
    eps = _discover_entry_points()
    records: list[dict[str, Any]] = []

    for backend_id in INITIAL_BACKENDS:
        pkg_name = BACKEND_PACKAGES.get(backend_id)
        pkg_version = get_installed_package_version(pkg_name) if pkg_name else None
        ep_matches = eps.get(backend_id, [])

        if len(ep_matches) > 1:
            records.append(
                {
                    "id": backend_id,
                    "status": "error",
                    "installed": pkg_version is not None,
                    "package": pkg_name,
                    "version": pkg_version,
                    "reason_code": "DUPLICATE_BACKEND_ID",
                }
            )
            continue

        if pkg_version is not None or ep_matches:
            records.append(
                {
                    "id": backend_id,
                    "status": "runtime_missing",
                    "installed": True,
                    "package": pkg_name,
                    "version": pkg_version,
                    "reason_code": "PROBE_NOT_IMPLEMENTED_M30",
                }
            )
        else:
            records.append(
                {
                    "id": backend_id,
                    "status": "runtime_missing",
                    "installed": False,
                    "package": pkg_name,
                    "version": None,
                    "reason_code": "BACKEND_NOT_INSTALLED",
                }
            )

    for backend_id in PLANNED_BACKENDS:
        records.append(
            {
                "id": backend_id,
                "status": "planned",
                "installed": False,
                "package": None,
                "version": None,
                "reason_code": "BACKEND_PLANNED_NOT_SHIPPED",
            }
        )

    return records


def build_detect_payload() -> dict[str, Any]:
    """
    Build a schema_version=1 payload for `phala gpu detect --json`.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "phala_version": get_phala_version(),
        "backend_abi_version": None,
        "command": "detect",
        "devices": detect_devices(),
        "backends": list_backends(),
        "checks": [
            {
                "name": "hardware_discovery",
                "status": "not_tested",
                "reason_code": "PROBE_NOT_IMPLEMENTED_M30",
                "message": "Hardware probing is scheduled for M30.",
            }
        ],
        "recommendation": None,
    }


def build_doctor_payload() -> dict[str, Any]:
    """
    Build a schema_version=1 payload for `phala gpu doctor --json`.
    """
    gpu_extra = has_gpu_extra()
    backends = list_backends()
    has_duplicate = any(b["reason_code"] == "DUPLICATE_BACKEND_ID" for b in backends)

    checks: list[dict[str, Any]] = [
        {
            "name": "cpu_core",
            "status": "pass",
            "reason_code": None,
            "message": "Phala CLI is running with stdlib-only core discovery.",
        },
        {
            "name": "gpu_extra",
            "status": "pass" if gpu_extra else "warn",
            "reason_code": None if gpu_extra else "GPU_EXTRA_NOT_INSTALLED",
            "message": (
                "phala-gpu is installed."
                if gpu_extra
                else "phala-gpu is not installed. Run: pip install \"phala[gpu]\""
            ),
        },
        {
            "name": "backend_registry",
            "status": "fail" if has_duplicate else "pass",
            "reason_code": "DUPLICATE_BACKEND_ID" if has_duplicate else None,
            "message": (
                "Duplicate backend entry points detected."
                if has_duplicate
                else "No duplicate backend entry points detected."
            ),
        },
        {
            "name": "hardware_discovery",
            "status": "not_tested",
            "reason_code": "PROBE_NOT_IMPLEMENTED_M30",
            "message": "Hardware probing is scheduled for M30.",
        },
        {
            "name": "memory_allocation",
            "status": "not_tested",
            "reason_code": "NO_BACKEND_RUNTIME",
            "message": "No functional GPU backend runtime is installed.",
        },
        {
            "name": "kernel_execution",
            "status": "not_tested",
            "reason_code": "NO_BACKEND_RUNTIME",
            "message": "No functional GPU backend runtime is installed.",
        },
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "phala_version": get_phala_version(),
        "backend_abi_version": None,
        "command": "doctor",
        "devices": detect_devices(),
        "backends": backends,
        "checks": checks,
        "recommendation": None,
    }

