# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik
"""M34 canonical schema_version=1 fixture validation tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PKG_ROOT = _REPO_ROOT / "packages" / "phala-gpu"
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from phala_gpu.diagnostics import validate_schema_v1  # noqa: E402


def _base_payload(command: str = "detect") -> dict:
    return {
        "schema_version": 1,
        "phala_version": "0.5.0",
        "backend_abi_version": None,
        "command": command,
        "devices": [],
        "backends": [
            {
                "id": "vulkan",
                "status": "runtime_missing",
                "installed": False,
                "package": "phala-backend-vulkan",
                "version": None,
                "reason_code": "VULKAN_LOADER_MISSING",
            },
            {
                "id": "cuda",
                "status": "planned",
                "installed": False,
                "package": None,
                "version": None,
                "reason_code": "BACKEND_PLANNED_NOT_SHIPPED",
            },
            {
                "id": "hip",
                "status": "planned",
                "installed": False,
                "package": None,
                "version": None,
                "reason_code": "BACKEND_PLANNED_NOT_SHIPPED",
            },
            {
                "id": "sycl",
                "status": "planned",
                "installed": False,
                "package": None,
                "version": None,
                "reason_code": "BACKEND_PLANNED_NOT_SHIPPED",
            },
        ],
        "checks": [
            {
                "name": "hardware_discovery",
                "status": "warn",
                "reason_code": "VULKAN_LOADER_MISSING",
                "message": "Vulkan loader not found; PCI/sysfs scan completed.",
            }
        ],
        "recommendation": None,
    }


def _intel_arc_payload() -> dict:
    p = _base_payload("detect")
    p["devices"] = [
        {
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
    ]
    p["backends"][0]["status"] = "compatible"
    p["backends"][0]["reason_code"] = "BACKEND_NOT_INSTALLED"
    p["checks"][0] = {
        "name": "hardware_discovery",
        "status": "pass",
        "reason_code": None,
        "message": "Detected 1 device(s) with Vulkan support.",
    }
    p["recommendation"] = {"backend": "vulkan", "reason_code": "VULKAN_GPU_DETECTED"}
    return p


def _duplicate_error_payload() -> dict:
    p = _base_payload("doctor")
    p["backends"][0]["status"] = "error"
    p["backends"][0]["reason_code"] = "DUPLICATE_BACKEND_ID"
    p["checks"].append(
        {
            "name": "backend_registry",
            "status": "fail",
            "reason_code": "DUPLICATE_BACKEND_ID",
            "message": "Duplicate backend entry points detected.",
        }
    )
    return p


def test_schema_v1_file_is_valid_json() -> None:
    schema_path = _REPO_ROOT / "docs" / "architecture" / "gpu" / "schema-v1.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema["properties"]["schema_version"]["const"] == 1
    assert "devices" in schema["required"]
    assert "backends" in schema["required"]
    assert "checks" in schema["required"]


@pytest.mark.parametrize(
    "factory",
    [_base_payload, _intel_arc_payload, _duplicate_error_payload],
)
def test_canonical_fixtures_pass_schema_v1(factory) -> None:
    ok, errors = validate_schema_v1(factory())
    assert ok is True, errors

