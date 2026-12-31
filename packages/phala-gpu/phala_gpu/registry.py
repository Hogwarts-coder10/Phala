# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik
"""
Backend registry and lazy entry-point contract (Draft 0.2 / M31).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import metadata
import re
from typing import Any, Callable

ENTRY_POINT_GROUP = "phala.gpu_backends"
EXPECTED_ABI_VERSION = 1

ALLOWLISTED_PACKAGES: dict[str, str] = {
    "vulkan": "phala-backend-vulkan",
}
INITIAL_BACKENDS: tuple[str, ...] = tuple(ALLOWLISTED_PACKAGES.keys())
PLANNED_BACKENDS: tuple[str, ...] = ("cuda", "hip", "sycl")
ALL_BACKENDS: tuple[str, ...] = INITIAL_BACKENDS + PLANNED_BACKENDS

_REQUIRED_DESCRIPTOR_KEYS: frozenset[str] = frozenset(
    {
        "backend_id",
        "package_name",
        "package_version",
        "phala_version_range",
        "runtime_version_range",
        "abi_version",
        "probe",
        "initialize",
    }
)

_SEMVER_RE = re.compile(r"^\s*(\d+)\.(\d+)\.(\d+)")
_CLAUSE_RE = re.compile(r"^\s*(>=|<=|!=|==|>|<)\s*(\d+(?:\.\d+){0,2})\s*$")


@dataclass(frozen=True)
class BackendEntry:
    """
    Metadata-only registry record (safe to build without calling ep.load()).
    """

    backend_id: str
    status: str  # "available" | "not_installed" | "planned" | "error"
    installed: bool
    package_name: str | None
    version: str | None
    reason_code: str | None
    entry_point_count: int = 0


@dataclass(frozen=True)
class BackendDescriptor:
    """
    Validated descriptor returned by a plugin's `register()` factory.
    """

    backend_id: str
    package_name: str
    package_version: str
    phala_version_range: str
    runtime_version_range: str
    abi_version: int
    probe: Callable[[], dict[str, Any]]
    initialize: Callable[..., Any]
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


def _parse_version(raw: str) -> tuple[int, int, int] | None:
    """
    Extract numeric (major, minor, patch) prefix from a version string.
    """
    match = _SEMVER_RE.match(raw)
    if match:
        return int(match.group(1)), int(match.group(2)), int(match.group(3))
    parts = raw.strip().split(".")
    if 1 <= len(parts) <= 3 and all(p.isdigit() for p in parts):
        nums = [int(p) for p in parts]
        while len(nums) < 3:
            nums.append(0)
        return nums[0], nums[1], nums[2]
    return None


def version_in_range(version: str, spec: str) -> bool:
    """
    Check whether `version` satisfies a comma-separated SemVer range spec.
    """
    parsed = _parse_version(version)
    if parsed is None:
        return False
    clauses = [c for c in spec.split(",") if c.strip()]
    if not clauses:
        return False
    for clause in clauses:
        match = _CLAUSE_RE.match(clause)
        if not match:
            return False
        op, target_raw = match.group(1), match.group(2)
        target = _parse_version(target_raw)
        if target is None:
            return False
        if op == ">=" and not (parsed >= target):
            return False
        elif op == "<=" and not (parsed <= target):
            return False
        elif op == ">" and not (parsed > target):
            return False
        elif op == "<" and not (parsed < target):
            return False
        elif op == "==" and not (parsed == target):
            return False
        elif op == "!=" and not (parsed != target):
            return False
    return True


def _installed_version(package_name: str) -> str | None:
    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return None


def _group_entry_points() -> dict[str, list[metadata.EntryPoint]]:
    grouped: dict[str, list[metadata.EntryPoint]] = {}
    for ep in metadata.entry_points(group=ENTRY_POINT_GROUP):
        grouped.setdefault(ep.name.lower(), []).append(ep)
    return grouped


def discover_registry() -> dict[str, BackendEntry]:
    """
    Build the backend registry using distribution metadata only.
    Never calls `ep.load()`. Duplicate backend IDs are flagged deterministically.
    """
    eps = _group_entry_points()
    registry: dict[str, BackendEntry] = {}

    for backend_id in INITIAL_BACKENDS:
        pkg_name = ALLOWLISTED_PACKAGES[backend_id]
        pkg_version = _installed_version(pkg_name)
        ep_matches = eps.get(backend_id, [])

        if len(ep_matches) > 1:
            registry[backend_id] = BackendEntry(
                backend_id=backend_id,
                status="error",
                installed=pkg_version is not None,
                package_name=pkg_name,
                version=pkg_version,
                reason_code="DUPLICATE_BACKEND_ID",
                entry_point_count=len(ep_matches),
            )
            continue

        if pkg_version is not None or ep_matches:
            registry[backend_id] = BackendEntry(
                backend_id=backend_id,
                status="available",
                installed=True,
                package_name=pkg_name,
                version=pkg_version,
                reason_code=None,
                entry_point_count=len(ep_matches),
            )
        else:
            registry[backend_id] = BackendEntry(
                backend_id=backend_id,
                status="not_installed",
                installed=False,
                package_name=pkg_name,
                version=None,
                reason_code="BACKEND_NOT_INSTALLED",
                entry_point_count=0,
            )

    for backend_id in PLANNED_BACKENDS:
        registry[backend_id] = BackendEntry(
            backend_id=backend_id,
            status="planned",
            installed=False,
            package_name=None,
            version=None,
            reason_code="BACKEND_PLANNED_NOT_SHIPPED",
            entry_point_count=len(eps.get(backend_id, [])),
        )

    return registry


def validate_descriptor(
    raw: Any,
    *,
    expected_backend_id: str,
    phala_version: str,
    expected_abi_version: int = EXPECTED_ABI_VERSION,
) -> tuple[BackendDescriptor | None, str | None]:
    """
    Validate a plugin `register()` descriptor without initializing it.
    Returns (descriptor, None) on success or (None, reason_code) on failure.
    """
    if not isinstance(raw, dict):
        return None, "INVALID_DESCRIPTOR_TYPE"

    missing = _REQUIRED_DESCRIPTOR_KEYS - set(raw.keys())
    if missing:
        return None, "DESCRIPTOR_MISSING_FIELDS"

    backend_id = raw["backend_id"]
    if not isinstance(backend_id, str) or backend_id.lower() != expected_backend_id.lower():
        return None, "BACKEND_ID_MISMATCH"

    expected_pkg = ALLOWLISTED_PACKAGES.get(expected_backend_id.lower())
    if expected_pkg is None or raw["package_name"] != expected_pkg:
        return None, "PACKAGE_NOT_ALLOWLISTED"

    abi = raw["abi_version"]
    if not isinstance(abi, int) or isinstance(abi, bool) or abi != expected_abi_version:
        return None, "ABI_VERSION_MISMATCH"

    if not callable(raw["probe"]) or not callable(raw["initialize"]):
        return None, "DESCRIPTOR_INVALID_HOOKS"

    phala_range = raw["phala_version_range"]
    if not isinstance(phala_range, str) or not version_in_range(phala_version, phala_range):
        return None, "PHALA_VERSION_INCOMPATIBLE"

    return (
        BackendDescriptor(
            backend_id=backend_id.lower(),
            package_name=str(raw["package_name"]),
            package_version=str(raw["package_version"]),
            phala_version_range=phala_range,
            runtime_version_range=str(raw["runtime_version_range"]),
            abi_version=abi,
            probe=raw["probe"],
            initialize=raw["initialize"],
            raw=dict(raw),
        ),
        None,
    )


def load_plugin_descriptor(
    backend_id: str,
    *,
    phala_version: str,
    expected_abi_version: int = EXPECTED_ABI_VERSION,
) -> tuple[BackendDescriptor | None, str | None]:
    """
    Explicitly load and validate ONE allowlisted backend plugin.
    Intended to be called only on user selection or inside an isolated probe.
    """
    bid = backend_id.lower()
    if bid in PLANNED_BACKENDS:
        return None, "BACKEND_PLANNED_NOT_SHIPPED"
    if bid not in ALLOWLISTED_PACKAGES:
        return None, "UNKNOWN_BACKEND"

    eps = _group_entry_points().get(bid, [])
    if len(eps) > 1:
        return None, "DUPLICATE_BACKEND_ID"
    if not eps:
        return None, "BACKEND_NOT_INSTALLED"

    factory = eps[0].load()
    if not callable(factory):
        return None, "INVALID_ENTRY_POINT"

    raw = factory()
    return validate_descriptor(
        raw,
        expected_backend_id=bid,
        phala_version=phala_version,
        expected_abi_version=expected_abi_version,
    )

