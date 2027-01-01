# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""
M36 tests for the phala-backend-vulkan Python plugin.
"""

from __future__ import annotations

import json
import subprocess
import sys

import phala_backend_vulkan
from phala_gpu.registry import discover_registry, validate_descriptor
from phala import _gpu_discovery as discovery


def test_import_is_lazy() -> None:
    code = (
        "import json, sys, phala_backend_vulkan; "
        "print(json.dumps('phala_backend_vulkan._native' in sys.modules))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout.strip()) is False

def test_descriptor_passes_m31_validation() -> None:
    desc = phala_backend_vulkan.register()
    validated, reason = validate_descriptor(
        desc,
        expected_backend_id="vulkan",
        phala_version=discovery.get_phala_version(),
    )
    assert reason is None
    assert validated is not None
    assert validated.abi_version == 1
    assert validated.package_name == "phala-backend-vulkan"

def test_registry_discovers_vulkan_as_available() -> None:
    reg = discover_registry()
    entry = reg["vulkan"]
    assert entry.installed is True
    assert entry.status == "available"
    assert entry.package_name == "phala-backend-vulkan"


def test_probe_and_self_test_on_hardware() -> None:
    probe_res = phala_backend_vulkan.probe()
    assert probe_res["ok"] is True, probe_res
    assert probe_res["abi_version"] == 1

    st_res = phala_backend_vulkan.run_self_test()
    try:
        assert st_res["ok"] is True, st_res
        assert st_res["max_abs_err"] <= 1e-5
    finally:
        phala_backend_vulkan.shutdown()

