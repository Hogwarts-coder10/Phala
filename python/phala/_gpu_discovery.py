# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik
#
"""
Stdlib-only GPU discovery and metadata helpers (M30: Linux/Vulkan probe).
"""

from __future__ import annotations

import ctypes
import os
from importlib import metadata
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
ENTRY_POINT_GROUP = "phala.gpu_backends"
INITIAL_BACKENDS: tuple[str, ...] = ("vulkan",)
PLANNED_BACKENDS: tuple[str, ...] = ("cuda", "hip", "sycl")
ALL_BACKENDS: tuple[str, ...] = INITIAL_BACKENDS + PLANNED_BACKENDS

BACKEND_PACKAGES: dict[str, str] = {
    "vulkan": "phala-backend-vulkan",
}

_PCI_VENDOR_MAP: dict[int, str] = {
    0x8086: "intel",
    0x10DE: "nvidia",
    0x1002: "amd",
}

# Vulkan 1.0 constants
_VK_SUCCESS = 0
_VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1
_VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1
_VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2
_VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU = 3
_VK_PHYSICAL_DEVICE_TYPE_CPU = 4
_VK_FEATURES_SHADER_FLOAT64_INDEX = 39
_VK_FEATURES_BOOL_COUNT = 55


def get_phala_version() -> str:
    """Return installed phala version without importing optional extras."""
    try:
        return metadata.version("phala")
    except metadata.PackageNotFoundError:
        return "0.0.0+unknown"


def get_installed_package_version(package_name: str) -> str | None:
    """Return distribution version if installed, else None."""
    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return None


def has_gpu_extra() -> bool:
    """Return True when the optional `phala-gpu` distribution is installed."""
    return get_installed_package_version("phala-gpu") is not None


def _discover_entry_points() -> dict[str, list[metadata.EntryPoint]]:
    """Enumerate `phala.gpu_backends` entry points lazily (never calls load())."""
    grouped: dict[str, list[metadata.EntryPoint]] = {}
    for ep in metadata.entry_points(group=ENTRY_POINT_GROUP):
        grouped.setdefault(ep.name.lower(), []).append(ep)
    return grouped


def normalize_pci_bdf(raw: str | None) -> str | None:
    """Normalize a PCI BDF string to `dddd:bb:dd.f` lowercase format."""
    if not raw:
        return None
    s = raw.strip().lower()
    parts = s.split(":")
    if len(parts) == 2:
        s = f"0000:{s}"
        parts = s.split(":")
    if len(parts) != 3 or "." not in parts[2]:
        return None
    domain, bus, dev_fn = parts
    dev, fn = dev_fn.split(".", 1)
    try:
        return f"{int(domain, 16):04x}:{int(bus, 16):02x}:{int(dev, 16):02x}.{int(fn, 16):x}"
    except ValueError:
        return None


def _read_hex_file(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip(), 16)
    except (OSError, ValueError):
        return None


def _unknown_caps() -> dict[str, str]:
    return {
        "fp32": "unknown",
        "fp64": "unknown",
        "fp16": "unknown",
        "bf16": "unknown",
    }


def probe_linux_sysfs(
    sysfs_root: Path = Path("/sys/bus/pci/devices"),
) -> list[dict[str, Any]]:
    """Enumerate PCI display controllers from Linux sysfs (read-only)."""
    if not sysfs_root.is_dir():
        return []

    devices: list[dict[str, Any]] = []
    for entry in sorted(sysfs_root.iterdir()):
        class_code = _read_hex_file(entry / "class")
        if class_code is None or (class_code >> 16) != 0x03:
            continue

        vendor_id = _read_hex_file(entry / "vendor")
        device_id = _read_hex_file(entry / "device")
        bdf = normalize_pci_bdf(entry.name)
        vendor = _PCI_VENDOR_MAP.get(vendor_id or -1, "unknown")
        name = f"PCI {vendor.upper()} Device {device_id:#06x}" if device_id is not None else "PCI Display Device"

        devices.append(
            {
                "identity": {
                    "runtime_id": f"pci:{bdf or entry.name}",
                    "pci_bdf": bdf,
                    "uuid": None,
                    "luid": None,
                },
                "name": name,
                "vendor": vendor,
                "integrated": None,
                "shared_memory": None,
                "memory_bytes": None,
                "available_backends": [],
                "capabilities": {},
                "_pci_device_id": device_id,
                "_device_type": "unknown",
            }
        )
    return devices


class _VkInstanceCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("pApplicationInfo", ctypes.c_void_p),
        ("enabledLayerCount", ctypes.c_uint32),
        ("ppEnabledLayerNames", ctypes.POINTER(ctypes.c_char_p)),
        ("enabledExtensionCount", ctypes.c_uint32),
        ("ppEnabledExtensionNames", ctypes.POINTER(ctypes.c_char_p)),
    ]


class _VkPhysicalDevicePropertiesPrefix(ctypes.Structure):
    _fields_ = [
        ("apiVersion", ctypes.c_uint32),
        ("driverVersion", ctypes.c_uint32),
        ("vendorID", ctypes.c_uint32),
        ("deviceID", ctypes.c_uint32),
        ("deviceType", ctypes.c_uint32),
        ("deviceName", ctypes.c_char * 256),
        ("pipelineCacheUUID", ctypes.c_uint8 * 16),
    ]


def _load_vulkan_loader() -> ctypes.CDLL | None:
    if os.name == "posix":
        candidates = ("libvulkan.so.1", "libvulkan.so")
    elif os.name == "nt":
        candidates = ("vulkan-1.dll",)
    else:
        return None

    for name in candidates:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def probe_vulkan() -> tuple[bool, list[dict[str, Any]], str | None]:
    """Read-only Vulkan loader and physical device probe via ctypes.

    Returns (loader_available, devices, error_reason_code).
    """
    lib = _load_vulkan_loader()
    if lib is None:
        return False, [], "VULKAN_LOADER_MISSING"

    try:
        vkCreateInstance = lib.vkCreateInstance
        vkCreateInstance.argtypes = [
            ctypes.POINTER(_VkInstanceCreateInfo),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        vkCreateInstance.restype = ctypes.c_int32

        vkDestroyInstance = lib.vkDestroyInstance
        vkDestroyInstance.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        vkDestroyInstance.restype = None

        vkEnumeratePhysicalDevices = lib.vkEnumeratePhysicalDevices
        vkEnumeratePhysicalDevices.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        vkEnumeratePhysicalDevices.restype = ctypes.c_int32

        vkGetPhysicalDeviceProperties = lib.vkGetPhysicalDeviceProperties
        vkGetPhysicalDeviceProperties.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        vkGetPhysicalDeviceProperties.restype = None

        vkGetPhysicalDeviceFeatures = lib.vkGetPhysicalDeviceFeatures
        vkGetPhysicalDeviceFeatures.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        vkGetPhysicalDeviceFeatures.restype = None
    except AttributeError:
        return False, [], "VULKAN_SYMBOLS_MISSING"

    create_info = _VkInstanceCreateInfo()
    create_info.sType = _VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
    instance = ctypes.c_void_p(0)

    res = vkCreateInstance(ctypes.byref(create_info), None, ctypes.byref(instance))
    if res != _VK_SUCCESS or not instance.value:
        return True, [], "VULKAN_INSTANCE_FAILED"

    devices: list[dict[str, Any]] = []
    try:
        count = ctypes.c_uint32(0)
        res = vkEnumeratePhysicalDevices(instance, ctypes.byref(count), None)
        if res != _VK_SUCCESS or count.value == 0:
            return True, [], "VULKAN_NO_DEVICES"

        phys_arr = (ctypes.c_void_p * count.value)()
        res = vkEnumeratePhysicalDevices(instance, ctypes.byref(count), phys_arr)
        if res != _VK_SUCCESS:
            return True, [], "VULKAN_ENUMERATE_FAILED"

        for idx in range(count.value):
            phys = ctypes.c_void_p(phys_arr[idx])
            props_buf = (ctypes.c_uint8 * 1024)()
            vkGetPhysicalDeviceProperties(phys, props_buf)
            props = _VkPhysicalDevicePropertiesPrefix.from_buffer(props_buf)

            feats_buf = (ctypes.c_uint32 * _VK_FEATURES_BOOL_COUNT)()
            vkGetPhysicalDeviceFeatures(phys, feats_buf)
            shader_fp64 = bool(feats_buf[_VK_FEATURES_SHADER_FLOAT64_INDEX])

            dev_type = props.deviceType
            if dev_type == _VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
                integrated: bool | None = True
                shared_memory: bool | None = True
                kind = "integrated"
            elif dev_type == _VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
                integrated = False
                shared_memory = False
                kind = "discrete"
            elif dev_type == _VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
                integrated = None
                shared_memory = None
                kind = "virtual"
            elif dev_type == _VK_PHYSICAL_DEVICE_TYPE_CPU:
                integrated = None
                shared_memory = None
                kind = "cpu"
            else:
                integrated = None
                shared_memory = None
                kind = "unknown"

            name = bytes(props.deviceName).split(b"\x00", 1)[0].decode(
                "utf-8", errors="replace"
            )
            vendor = _PCI_VENDOR_MAP.get(props.vendorID, "unknown")
            uuid_hex = bytes(props.pipelineCacheUUID).hex()

            caps = _unknown_caps()
            caps["fp32"] = "supported"
            caps["fp64"] = "supported" if shader_fp64 else "unsupported"

            devices.append(
                {
                    "identity": {
                        "runtime_id": f"vulkan:{idx}",
                        "pci_bdf": None,
                        "uuid": None,  # pipelineCacheUUID is not a cross-API device UUID
                        "luid": None,
                    },
                    "name": name,
                    "vendor": vendor,
                    "integrated": integrated,
                    "shared_memory": shared_memory,
                    "memory_bytes": None,
                    "available_backends": ["vulkan"],
                    "capabilities": {"vulkan": caps},
                    "_pci_device_id": int(props.deviceID),
                    "_device_type": kind,
                    "_vk_pipeline_cache_uuid": uuid_hex,
                }
            )
    finally:
        vkDestroyInstance(instance, None)

    return True, devices, None


def _strip_internal_fields(dev: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in dev.items() if not k.startswith("_")}


def merge_devices(
    sysfs_devices: list[dict[str, Any]],
    vulkan_devices: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Conservatively merge sysfs and Vulkan observations.

    Rules (Draft 0.2 Section 6):
    1. Exact normalized PCI BDF match always merges.
    2. If Vulkan lacks PCI BDF, merge only when a UNIQUE (vendor, pci_device_id)
       pair matches between sysfs and a non-CPU Vulkan device.
    3. Never merge by vendor or name alone.
    """
    merged = [dict(d) for d in sysfs_devices]
    used_sysfs: set[int] = set()

    for vk in vulkan_devices:
        vk_bdf = vk["identity"].get("pci_bdf")
        vk_kind = vk.get("_device_type", "unknown")
        vk_vendor = vk["vendor"]
        vk_dev_id = vk.get("_pci_device_id")

        match_idx: int | None = None
        if vk_bdf:
            for idx, sys_dev in enumerate(merged):
                if idx not in used_sysfs and sys_dev["identity"].get("pci_bdf") == vk_bdf:
                    match_idx = idx
                    break
        elif vk_kind != "cpu" and vk_vendor != "unknown" and vk_dev_id is not None:
            candidates = [
                idx
                for idx, sys_dev in enumerate(merged)
                if idx not in used_sysfs
                and sys_dev["vendor"] == vk_vendor
                and sys_dev.get("_pci_device_id") == vk_dev_id
            ]
            if len(candidates) == 1:
                vk_same_pair = sum(
                    1
                    for other in vulkan_devices
                    if other.get("_device_type") != "cpu"
                    and other["vendor"] == vk_vendor
                    and other.get("_pci_device_id") == vk_dev_id
                )
                if vk_same_pair == 1:
                    match_idx = candidates[0]

        if match_idx is None:
            merged.append(dict(vk))
            continue

        used_sysfs.add(match_idx)
        target = merged[match_idx]
        target["name"] = vk["name"]
        if target["integrated"] is None:
            target["integrated"] = vk["integrated"]
        if target["shared_memory"] is None:
            target["shared_memory"] = vk["shared_memory"]
        if "vulkan" not in target["available_backends"]:
            target["available_backends"] = [*target["available_backends"], "vulkan"]
        target["capabilities"] = {**target["capabilities"], **vk["capabilities"]}
        target["_device_type"] = vk_kind

    return [_strip_internal_fields(d) for d in merged]


def _has_real_vulkan_gpu(devices: list[dict[str, Any]]) -> bool:
    for dev in devices:
        if "vulkan" not in dev.get("available_backends", []):
            continue
        name_lower = dev.get("name", "").lower()
        if "llvmpipe" in name_lower or "lavapipe" in name_lower:
            continue
        return True
    return False


def detect_devices() -> list[dict[str, Any]]:
    """Run read-only Linux sysfs + Vulkan discovery and deduplicate."""
    sysfs_devs = probe_linux_sysfs()
    _loader_ok, vk_devs, _reason = probe_vulkan()
    return merge_devices(sysfs_devs, vk_devs)


def list_backends(
    *,
    loader_available: bool | None = None,
    has_vulkan_gpu: bool | None = None,
    vulkan_reason: str | None = None,
) -> list[dict[str, Any]]:
    """Return backend registry status using distribution metadata and probe state."""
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

        installed = pkg_version is not None or bool(ep_matches)
        if loader_available is None:
            status = "runtime_missing"
            reason = "PROBE_NOT_RUN"
        elif not loader_available:
            status = "runtime_missing"
            reason = vulkan_reason or "VULKAN_LOADER_MISSING"
        elif has_vulkan_gpu:
            status = "compatible"
            reason = "BACKEND_NOT_INSTALLED" if not installed else None
        else:
            status = "incompatible"
            reason = vulkan_reason or "NO_COMPATIBLE_GPU"

        records.append(
            {
                "id": backend_id,
                "status": status,
                "installed": installed,
                "package": pkg_name,
                "version": pkg_version,
                "reason_code": reason,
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
    """Build a schema_version=1 payload for `phala gpu detect --json`."""
    sysfs_devs = probe_linux_sysfs()
    loader_ok, vk_devs, vk_reason = probe_vulkan()
    devices = merge_devices(sysfs_devs, vk_devs)
    vk_gpu = _has_real_vulkan_gpu(devices)
    backends = list_backends(
        loader_available=loader_ok,
        has_vulkan_gpu=vk_gpu,
        vulkan_reason=vk_reason,
    )

    recommendation = (
        {"backend": "vulkan", "reason_code": "VULKAN_GPU_DETECTED"}
        if vk_gpu
        else None
    )

    if vk_gpu:
        hw_check = {
            "name": "hardware_discovery",
            "status": "pass",
            "reason_code": None,
            "message": f"Detected {len(devices)} device(s) with Vulkan support.",
        }
    elif not loader_ok:
        hw_check = {
            "name": "hardware_discovery",
            "status": "warn",
            "reason_code": vk_reason or "VULKAN_LOADER_MISSING",
            "message": "Vulkan loader not found; PCI/sysfs scan completed.",
        }
    else:
        hw_check = {
            "name": "hardware_discovery",
            "status": "pass",
            "reason_code": "NO_COMPATIBLE_GPU" if not devices else vk_reason,
            "message": f"Discovery completed ({len(devices)} device(s) found).",
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "phala_version": get_phala_version(),
        "backend_abi_version": None,
        "command": "detect",
        "devices": devices,
        "backends": backends,
        "checks": [hw_check],
        "recommendation": recommendation,
    }


def build_doctor_payload() -> dict[str, Any]:
    """Build a schema_version=1 payload for `phala gpu doctor --json`."""
    detect_payload = build_detect_payload()
    gpu_extra = has_gpu_extra()
    backends = detect_payload["backends"]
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
                else 'phala-gpu is not installed. Run: pip install "phala[gpu]"'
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
        *detect_payload["checks"],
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
        "devices": detect_payload["devices"],
        "backends": backends,
        "checks": checks,
        "recommendation": detect_payload["recommendation"],
    }

