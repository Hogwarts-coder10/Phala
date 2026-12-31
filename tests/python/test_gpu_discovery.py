# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik
#
"""
Unit tests for M30 Linux sysfs/Vulkan discovery and conservative dedup.
"""

from __future__ import annotations

import os
import pytest

from pathlib import Path
from unittest import mock

from phala import _gpu_discovery as discovery


def test_normalize_pci_bdf() -> None:
    assert discovery.normalize_pci_bdf("0000:00:02.0") == "0000:00:02.0"
    assert discovery.normalize_pci_bdf("0:2.0") == "0000:00:02.0"
    assert discovery.normalize_pci_bdf("0000:0A:1F.3") == "0000:0a:1f.3"
    assert discovery.normalize_pci_bdf("invalid") is None
    assert discovery.normalize_pci_bdf(None) is None


@pytest.mark.skipif(
    os.name == "nt",
    reason="Linux sysfs PCI BDF directory names contain ':' which are invalid on Windows.",
)
def test_probe_linux_sysfs_filters_display_class(tmp_path: Path) -> None:
    gpu_dir = tmp_path / "0000:00:02.0"
    gpu_dir.mkdir()
    (gpu_dir / "class").write_text("0x030000\n", encoding="utf-8")
    (gpu_dir / "vendor").write_text("0x8086\n", encoding="utf-8")
    (gpu_dir / "device").write_text("0x7d55\n", encoding="utf-8")

    net_dir = tmp_path / "0000:00:14.3"
    net_dir.mkdir()
    (net_dir / "class").write_text("0x028000\n", encoding="utf-8")
    (net_dir / "vendor").write_text("0x8086\n", encoding="utf-8")
    (net_dir / "device").write_text("0x7e40\n", encoding="utf-8")

    devs = discovery.probe_linux_sysfs(tmp_path)
    assert len(devs) == 1
    assert devs[0]["identity"]["pci_bdf"] == "0000:00:02.0"
    assert devs[0]["vendor"] == "intel"
    assert devs[0]["integrated"] is None


def test_merge_devices_unique_vendor_and_device_id() -> None:
    sysfs = [
        {
            "identity": {
                "runtime_id": "pci:0000:00:02.0",
                "pci_bdf": "0000:00:02.0",
                "uuid": None,
                "luid": None,
            },
            "name": "PCI INTEL Device 0x7d55",
            "vendor": "intel",
            "integrated": None,
            "shared_memory": None,
            "memory_bytes": None,
            "available_backends": [],
            "capabilities": {},
            "_pci_device_id": 0x7D55,
            "_device_type": "unknown",
        }
    ]
    vk = [
        {
            "identity": {
                "runtime_id": "vulkan:0",
                "pci_bdf": None,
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
                    "fp64": "unsupported",
                    "fp16": "unknown",
                    "bf16": "unknown",
                }
            },
            "_pci_device_id": 0x7D55,
            "_device_type": "integrated",
        }
    ]
    merged = discovery.merge_devices(sysfs, vk)
    assert len(merged) == 1
    assert merged[0]["name"] == "Intel(R) Arc(tm) Graphics (MTL)"
    assert merged[0]["identity"]["pci_bdf"] == "0000:00:02.0"
    assert merged[0]["integrated"] is True
    assert merged[0]["available_backends"] == ["vulkan"]
    assert "_pci_device_id" not in merged[0]


def test_merge_devices_does_not_merge_ambiguous_same_vendor_devices() -> None:
    def _mk_sys(bdf: str) -> dict:
        return {
            "identity": {"runtime_id": f"pci:{bdf}", "pci_bdf": bdf, "uuid": None, "luid": None},
            "name": "PCI NVIDIA Device 0x2684",
            "vendor": "nvidia",
            "integrated": None,
            "shared_memory": None,
            "memory_bytes": None,
            "available_backends": [],
            "capabilities": {},
            "_pci_device_id": 0x2684,
            "_device_type": "unknown",
        }

    vk = [
        {
            "identity": {"runtime_id": "vulkan:0", "pci_bdf": None, "uuid": None, "luid": None},
            "name": "RTX 4090",
            "vendor": "nvidia",
            "integrated": False,
            "shared_memory": False,
            "memory_bytes": None,
            "available_backends": ["vulkan"],
            "capabilities": {},
            "_pci_device_id": 0x2684,
            "_device_type": "discrete",
        }
    ]
    merged = discovery.merge_devices([_mk_sys("0000:01:00.0"), _mk_sys("0000:02:00.0")], vk)
    assert len(merged) == 3


def test_probe_vulkan_missing_loader() -> None:
    with mock.patch.object(discovery, "_load_vulkan_loader", return_value=None):
        ok, devs, reason = discovery.probe_vulkan()
    assert ok is False
    assert devs == []
    assert reason == "VULKAN_LOADER_MISSING"


def test_software_vulkan_device_not_recommended() -> None:
    llvmpipe = [
        {
            "identity": {"runtime_id": "vulkan:0", "pci_bdf": None, "uuid": None, "luid": None},
            "name": "llvmpipe (LLVM 18.1.8, 256 bits)",
            "vendor": "unknown",
            "integrated": None,
            "shared_memory": None,
            "memory_bytes": None,
            "available_backends": ["vulkan"],
            "capabilities": {},
        }
    ]
    assert discovery._has_real_vulkan_gpu(llvmpipe) is False

