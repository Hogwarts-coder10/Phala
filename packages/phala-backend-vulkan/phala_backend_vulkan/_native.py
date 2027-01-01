# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""
Lazy ctypes bridge to libphala_vulkan.so (ABI v1).
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import threading
from typing import Any

_ERR_BUF_SIZE = 512
_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None


def _candidate_paths() -> tuple[Path, ...]:
    pkg_dir = Path(__file__).resolve().parent
    return (
        pkg_dir / "libphala_vulkan.so",
        Path("/tmp/phala-vk-build/libphala_vulkan.so"),
    )


def _load_library() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LOCK:
        if _LIB is not None:
            return _LIB
        for path in _candidate_paths():
            if path.is_file():
                lib = ctypes.CDLL(str(path))
                lib.phala_backend_get_abi_version.argtypes = []
                lib.phala_backend_get_abi_version.restype = ctypes.c_uint32

                lib.phala_backend_probe.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_char_p,
                    ctypes.c_size_t,
                ]
                lib.phala_backend_probe.restype = ctypes.c_int

                lib.phala_backend_init.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_size_t,
                ]
                lib.phala_backend_init.restype = ctypes.c_int

                lib.phala_backend_shutdown.argtypes = []
                lib.phala_backend_shutdown.restype = None

                lib.phala_backend_run_self_test.argtypes = [
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_char_p,
                    ctypes.c_size_t,
                ]
                lib.phala_backend_run_self_test.restype = ctypes.c_int

                _LIB = lib
                return lib
        searched = ", ".join(str(p) for p in _candidate_paths())
        raise RuntimeError(f"libphala_vulkan.so not found (searched: {searched})")


def get_abi_version() -> int:
    return int(_load_library().phala_backend_get_abi_version())


def probe() -> dict[str, Any]:
    """Probe Vulkan loader and compute queue availability without initializing."""
    try:
        lib = _load_library()
    except OSError as exc:
        return {"ok": False, "reason_code": "NATIVE_LIBRARY_LOAD_FAILED", "error": str(exc)}
    except RuntimeError as exc:
        return {"ok": False, "reason_code": "NATIVE_LIBRARY_MISSING", "error": str(exc)}

    err = ctypes.create_string_buffer(_ERR_BUF_SIZE)
    rc = lib.phala_backend_probe(None, err, _ERR_BUF_SIZE)
    if rc != 0:
        msg = err.value.decode("utf-8", errors="replace") or "Vulkan probe failed."
        return {"ok": False, "reason_code": "VULKAN_PROBE_FAILED", "error": msg}

    return {
        "ok": True,
        "abi_version": int(lib.phala_backend_get_abi_version()),
        "reason_code": None,
        "error": None,
    }


def initialize() -> dict[str, Any]:
    """Initialize the Vulkan compute context."""
    try:
        lib = _load_library()
    except (OSError, RuntimeError) as exc:
        return {"ok": False, "reason_code": "NATIVE_LIBRARY_LOAD_FAILED", "error": str(exc)}

    err = ctypes.create_string_buffer(_ERR_BUF_SIZE)
    rc = lib.phala_backend_init(err, _ERR_BUF_SIZE)
    if rc != 0:
        msg = err.value.decode("utf-8", errors="replace") or "Vulkan init failed."
        return {"ok": False, "reason_code": "VULKAN_INIT_FAILED", "error": msg}
    return {"ok": True, "reason_code": None, "error": None}


def run_self_test() -> dict[str, Any]:
    """Run the embedded SPIR-V FP32 vec_add self-test (auto-initializes if needed)."""
    init_res = initialize()
    if not init_res["ok"]:
        return init_res

    lib = _load_library()
    max_err = ctypes.c_float(-1.0)
    err = ctypes.create_string_buffer(_ERR_BUF_SIZE)
    rc = lib.phala_backend_run_self_test(ctypes.byref(max_err), err, _ERR_BUF_SIZE)
    if rc != 0:
        msg = err.value.decode("utf-8", errors="replace") or "Vulkan self-test failed."
        return {
            "ok": False,
            "reason_code": "VULKAN_SELF_TEST_FAILED",
            "max_abs_err": float(max_err.value),
            "error": msg,
        }
    return {
        "ok": True,
        "reason_code": None,
        "max_abs_err": float(max_err.value),
        "error": None,
    }


def shutdown() -> None:
    if _LIB is not None:
        _LIB.phala_backend_shutdown()

