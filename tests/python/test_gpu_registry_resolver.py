# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik
"""Unit tests for M31 phala-gpu registry and resolver."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import mock

# Allow importing packages/phala-gpu without installing it separately yet.
_PKG_ROOT = Path(__file__).resolve().parents[2] / "packages" / "phala-gpu"
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from phala_gpu import registry, resolver  # noqa: E402


def _intel_arc_device() -> dict:
    return {
        "identity": {
            "runtime_id": "pci:0000:00:02.0",
            "pci_bdf": "0000:00:02.0",
            "uuid": None,
            "luid": None,
        },
        "name": "Intel(R) Arc(tm) Graphics (MTL)",
        "vendor": "intel",
        "integrated": True,
        "shared_memory": True,
        "memory_bytes": None,
        "available_backends": ["vulkan"],
        "capabilities": {
            "vulkan": {
                "fp32": "supported",
                "fp64": "supported",
                "fp16": "unknown",
                "bf16": "unknown",
            }
        },
    }


def _valid_descriptor(**overrides: object) -> dict:
    base = {
        "backend_id": "vulkan",
        "package_name": "phala-backend-vulkan",
        "package_version": "0.1.0",
        "phala_version_range": ">=0.4.0,<0.6.0",
        "runtime_version_range": ">=0.1.0,<0.2.0",
        "abi_version": 1,
        "probe": lambda: {"ok": True},
        "initialize": lambda: None,
    }
    base.update(overrides)
    return base


def test_discover_registry_never_calls_load_and_flags_duplicates() -> None:
    def _boom() -> None:
        raise AssertionError("ep.load() must not be called during discovery")

    ep1 = SimpleNamespace(name="vulkan", load=_boom)
    ep2 = SimpleNamespace(name="vulkan", load=_boom)
    with mock.patch.object(registry.metadata, "entry_points", return_value=[ep1, ep2]):
        reg = registry.discover_registry()

    assert reg["vulkan"].status == "error"
    assert reg["vulkan"].reason_code == "DUPLICATE_BACKEND_ID"
    assert reg["cuda"].status == "planned"
    assert reg["hip"].status == "planned"
    assert reg["sycl"].status == "planned"


def test_validate_descriptor_checks_abi_and_version_range() -> None:
    desc, err = registry.validate_descriptor(
        _valid_descriptor(), expected_backend_id="vulkan", phala_version="0.5.0"
    )
    assert err is None
    assert desc is not None
    assert desc.backend_id == "vulkan"

    _, err_abi = registry.validate_descriptor(
        _valid_descriptor(abi_version=99),
        expected_backend_id="vulkan",
        phala_version="0.5.0",
    )
    assert err_abi == "ABI_VERSION_MISMATCH"

    _, err_ver = registry.validate_descriptor(
        _valid_descriptor(phala_version_range=">=1.0.0,<2.0.0"),
        expected_backend_id="vulkan",
        phala_version="0.5.0",
    )
    assert err_ver == "PHALA_VERSION_INCOMPATIBLE"


def test_resolve_backend_recommends_vulkan_for_intel_arc() -> None:
    reg = {
        "vulkan": registry.BackendEntry(
            backend_id="vulkan",
            status="not_installed",
            installed=False,
            package_name="phala-backend-vulkan",
            version=None,
            reason_code="BACKEND_NOT_INSTALLED",
        )
    }
    res = resolver.resolve_backend([_intel_arc_device()], registry=reg)
    assert res.status == "compatible"
    assert res.backend == "vulkan"
    assert res.installed is False
    assert res.reason_code == "VULKAN_GPU_DETECTED"


def test_resolve_backend_rejects_planned_and_unknown() -> None:
    res_cuda = resolver.resolve_backend([_intel_arc_device()], requested_backend="cuda")
    assert res_cuda.status == "planned"
    assert res_cuda.reason_code == "BACKEND_PLANNED_NOT_SHIPPED"

    res_unk = resolver.resolve_backend([_intel_arc_device()], requested_backend="metal")
    assert res_unk.status == "error"
    assert res_unk.reason_code == "UNKNOWN_BACKEND"


def test_resolve_backend_ignores_llvmpipe() -> None:
    sw = _intel_arc_device()
    sw["name"] = "llvmpipe (LLVM 18.1.8, 256 bits)"
    res = resolver.resolve_backend([sw], registry={})
    assert res.status == "incompatible"
    assert res.backend is None
    assert res.reason_code == "NO_COMPATIBLE_GPU"

