# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""
Extended GPU diagnostics and schema v1 validation (Draft 0.2 / M33).
"""

from __future__ import annotations

import platform
from typing import Any

from phala import _gpu_discovery as discovery
from phala_gpu.registry import (
    EXPECTED_ABI_VERSION,
    discover_registry,
)
from phala_gpu.resolver import resolve_backend

_REQUIRED_TOP_LEVEL: frozenset[str] = frozenset(
    {
        "schema_version",
        "phala_version",
        "backend_abi_version",
        "command",
        "devices",
        "backends",
        "checks",
        "recommendation",
    }
)
_VALID_CHECK_STATUSES: frozenset[str] = frozenset({"pass", "fail", "warn", "not_tested"})
_VALID_BACKEND_STATUSES: frozenset[str] = frozenset(
    {"compatible", "incompatible", "runtime_missing", "planned", "error"}
)


def validate_schema_v1(payload: dict[str, Any]) -> tuple[bool, list[str]]:
    """
    Validate a CLI JSON payload against Phala GPU CLI Schema v1.
    """

    errors: list[str] = []
    if not isinstance(payload, dict):
        return False, ["Payload must be a JSON object."]

    missing = _REQUIRED_TOP_LEVEL - set(payload.keys())
    if missing:
        errors.append(f"Missing top-level keys: {sorted(missing)}")

    if payload.get("schema_version") != 1:
        errors.append(f"schema_version must be 1, got {payload.get('schema_version')!r}")

    if payload.get("command") not in {"detect", "doctor"}:
        errors.append(f"Invalid command: {payload.get('command')!r}")

    abi = payload.get("backend_abi_version")
    if abi is not None and (not isinstance(abi, int) or isinstance(abi, bool) or abi < 1):
        errors.append(f"Invalid backend_abi_version: {abi!r}")

    checks = payload.get("checks")
    if not isinstance(checks, list):
        errors.append("checks must be a list.")
    else:
        for idx, chk in enumerate(checks):
            if not isinstance(chk, dict):
                errors.append(f"checks[{idx}] must be an object.")
                continue
            if chk.get("status") not in _VALID_CHECK_STATUSES:
                errors.append(f"checks[{idx}].status invalid: {chk.get('status')!r}")

    backends = payload.get("backends")
    if not isinstance(backends, list):
        errors.append("backends must be a list.")
    else:
        for idx, b in enumerate(backends):
            if not isinstance(b, dict):
                errors.append(f"backends[{idx}] must be an object.")
                continue
            if b.get("status") not in _VALID_BACKEND_STATUSES:
                errors.append(f"backends[{idx}].status invalid: {b.get('status')!r}")

    return len(errors) == 0, errors


def collect_info() -> dict[str, Any]:
    """
    Collect full environment, device, and registry metadata for `phala gpu info`.
    """

    detect_payload = discovery.build_detect_payload()
    reg = discover_registry()
    devices = detect_payload["devices"]
    resolution = resolve_backend(
        devices,
        registry=reg,
        os_name=platform.system().lower(),
    )
    return {
        "phala_version": detect_payload["phala_version"],
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "gpu_extra_installed": True,
        "expected_abi_version": EXPECTED_ABI_VERSION,
        "devices": devices,
        "backends": detect_payload["backends"],
        "registry": {
            bid: {
                "status": entry.status,
                "installed": entry.installed,
                "package": entry.package_name,
                "version": entry.version,
                "reason_code": entry.reason_code,
            }
            for bid, entry in reg.items()
        },
        "resolution": {
            "status": resolution.status,
            "backend": resolution.backend,
            "reason_code": resolution.reason_code,
            "reasons": list(resolution.reasons),
        },
    }


def collect_doctor_payload() -> dict[str, Any]:
    """
    Build an extended schema_version=1 payload for `phala gpu doctor`.
    """

    payload = discovery.build_doctor_payload()
    reg = discover_registry()
    devices = payload["devices"]
    resolution = resolve_backend(
        devices,
        registry=reg,
        os_name=platform.system().lower(),
    )

    checks = list(payload["checks"])
    runtime_checks = _run_vulkan_runtime_checks(reg)
    if runtime_checks is not None:
        checks = [runtime_checks.get(c["name"], c) for c in checks]

    if resolution.status == "compatible":
        checks.append(
            {
                "name": "backend_resolver",
                "status": "pass" if resolution.installed else "warn",
                "reason_code": resolution.reason_code,
                "message": " ".join(resolution.reasons),
            }
        )
    elif resolution.status == "error":
        checks.append(
            {
                "name": "backend_resolver",
                "status": "fail",
                "reason_code": resolution.reason_code,
                "message": " ".join(resolution.reasons),
            }
        )
    else:
        checks.append(
            {
                "name": "backend_resolver",
                "status": "warn",
                "reason_code": resolution.reason_code,
                "message": " ".join(resolution.reasons),
            }
        )

    payload["checks"] = checks
    return payload


def _run_vulkan_runtime_checks(
    reg: dict[str, Any],
) -> dict[str, dict[str, Any]] | None:
    """
    Run live Vulkan alloc/exec checks if the backend plugin is available.
    Returns updated check dicts for `memory_allocation` and `kernel_execution`,
    or `None` to leave them as `not_tested`.
    """
    entry = reg.get("vulkan")
    if entry is None or not entry.installed or entry.status != "available":
        return None

    try:
        import phala_backend_vulkan
    except Exception as exc:
        msg = f"Failed to import phala_backend_vulkan: {exc}"
        return {
            "memory_allocation": {
                "name": "memory_allocation",
                "status": "fail",
                "reason_code": "BACKEND_IMPORT_FAILED",
                "message": msg,
            },
            "kernel_execution": {
                "name": "kernel_execution",
                "status": "fail",
                "reason_code": "BACKEND_IMPORT_FAILED",
                "message": msg,
            },
        }

    probe_res = phala_backend_vulkan.probe()
    if not probe_res.get("ok"):
        # No usable Vulkan runtime/device (e.g. headless CI with wheel installed).
        reason = probe_res.get("error") or "Vulkan probe did not find a usable device."
        return {
            "memory_allocation": {
                "name": "memory_allocation",
                "status": "not_tested",
                "reason_code": probe_res.get("reason_code"),
                "message": f"Skipped: {reason}",
            },
            "kernel_execution": {
                "name": "kernel_execution",
                "status": "not_tested",
                "reason_code": probe_res.get("reason_code"),
                "message": f"Skipped: {reason}",
            },
        }

    try:
        st_res = phala_backend_vulkan.run_self_test()
    finally:
        phala_backend_vulkan.shutdown()

    if st_res.get("ok"):
        max_err = st_res.get("max_abs_err", 0.0)
        return {
            "memory_allocation": {
                "name": "memory_allocation",
                "status": "pass",
                "reason_code": None,
                "message": "Vulkan host-visible storage buffer allocation and mapping verified.",
            },
            "kernel_execution": {
                "name": "kernel_execution",
                "status": "pass",
                "reason_code": None,
                "message": f"Embedded SPIR-V FP32 vec_add passed (max_abs_err={max_err:g}).",
            },
        }

    err_msg = st_res.get("error") or "Vulkan self-test failed."
    rc = st_res.get("reason_code") or "VULKAN_SELF_TEST_FAILED"
    return {
        "memory_allocation": {
            "name": "memory_allocation",
            "status": "fail",
            "reason_code": rc,
            "message": err_msg,
        },
        "kernel_execution": {
            "name": "kernel_execution",
            "status": "fail",
            "reason_code": rc,
            "message": err_msg,
        },
    }

def run_gpu_test(backend_id: str = "vulkan") -> dict[str, Any]:
    """
    Run the backend's built-in kernel correctness self-test against a CPU reference.
    """
    import time

    reg = discover_registry()
    bid = backend_id.strip().lower()
    entry = reg.get(bid)

    if entry is None:
        return {
            "ok": False,
            "status": "fail",
            "backend": bid,
            "reason_code": "UNKNOWN_BACKEND",
            "message": f"Unknown backend '{bid}'.",
        }
    if entry.status == "planned":
        return {
            "ok": False,
            "status": "not_tested",
            "backend": bid,
            "reason_code": "BACKEND_PLANNED_NOT_SHIPPED",
            "message": f"Backend '{bid}' is planned and not shipped in this release.",
        }
    if not entry.installed or entry.status != "available":
        return {
            "ok": False,
            "status": "not_tested",
            "backend": bid,
            "reason_code": entry.reason_code or "BACKEND_NOT_INSTALLED",
            "message": f"Backend '{bid}' is not installed. Run 'phala gpu setup --backend {bid}' first.",
        }

    try:
        import phala_backend_vulkan
    except Exception as exc:
        return {
            "ok": False,
            "status": "fail",
            "backend": bid,
            "reason_code": "BACKEND_IMPORT_FAILED",
            "message": f"Failed to import phala_backend_vulkan: {exc}",
        }

    probe_res = phala_backend_vulkan.probe()
    if not probe_res.get("ok"):
        return {
            "ok": False,
            "status": "not_tested",
            "backend": bid,
            "reason_code": probe_res.get("reason_code"),
            "message": probe_res.get("error") or "No usable Vulkan device found.",
        }

    t0 = time.perf_counter()
    try:
        st_res = phala_backend_vulkan.run_self_test()
    finally:
        phala_backend_vulkan.shutdown()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if st_res.get("ok"):
        max_err = st_res.get("max_abs_err", 0.0)
        return {
            "ok": True,
            "status": "pass",
            "backend": bid,
            "reason_code": None,
            "max_abs_err": float(max_err),
            "elapsed_ms": elapsed_ms,
            "message": f"Vulkan FP32 self-test passed (max_abs_err={max_err:g}, {elapsed_ms:.2f} ms).",
        }

    return {
        "ok": False,
        "status": "fail",
        "backend": bid,
        "reason_code": st_res.get("reason_code") or "VULKAN_SELF_TEST_FAILED",
        "elapsed_ms": elapsed_ms,
        "message": st_res.get("error") or "Vulkan self-test failed.",
    }


def run_gpu_benchmark(
    backend_id: str = "vulkan",
    *,
    warmup: int = 2,
    iters: int = 10,
) -> dict[str, Any]:
    """
    Time repeated executions of the backend's built-in FP32 self-test.
    """
    import statistics
    import time

    reg = discover_registry()
    bid = backend_id.strip().lower()
    entry = reg.get(bid)

    if entry is None or entry.status == "planned" or not entry.installed or entry.status != "available":
        return {
            "ok": False,
            "status": "not_tested",
            "backend": bid,
            "reason_code": entry.reason_code if entry else "UNKNOWN_BACKEND",
            "message": f"Backend '{bid}' is not available. Run 'phala gpu setup' first.",
        }

    try:
        import phala_backend_vulkan
    except Exception as exc:
        return {
            "ok": False,
            "status": "fail",
            "backend": bid,
            "reason_code": "BACKEND_IMPORT_FAILED",
            "message": f"Failed to import phala_backend_vulkan: {exc}",
        }

    probe_res = phala_backend_vulkan.probe()
    if not probe_res.get("ok"):
        return {
            "ok": False,
            "status": "not_tested",
            "backend": bid,
            "reason_code": probe_res.get("reason_code"),
            "message": probe_res.get("error") or "No usable Vulkan device found.",
        }

    times_ms: list[float] = []
    try:
        for _ in range(max(0, warmup)):
            res = phala_backend_vulkan.run_self_test()
            if not res.get("ok"):
                return {
                    "ok": False,
                    "status": "fail",
                    "backend": bid,
                    "reason_code": res.get("reason_code") or "VULKAN_SELF_TEST_FAILED",
                    "message": res.get("error") or "Warmup self-test failed.",
                }

        for _ in range(max(1, iters)):
            t0 = time.perf_counter()
            res = phala_backend_vulkan.run_self_test()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if not res.get("ok"):
                return {
                    "ok": False,
                    "status": "fail",
                    "backend": bid,
                    "reason_code": res.get("reason_code") or "VULKAN_SELF_TEST_FAILED",
                    "message": res.get("error") or "Benchmark self-test failed.",
                }
            times_ms.append(elapsed_ms)
    finally:
        phala_backend_vulkan.shutdown()

    mean_ms = statistics.mean(times_ms)
    std_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
    return {
        "ok": True,
        "status": "pass",
        "backend": bid,
        "reason_code": None,
        "warmup": warmup,
        "iters": len(times_ms),
        "mean_ms": mean_ms,
        "std_ms": std_ms,
        "min_ms": min(times_ms),
        "max_ms": max(times_ms),
        "message": (
            f"Vulkan self-test benchmark ({len(times_ms)} iters): "
            f"{mean_ms:.2f} ± {std_ms:.2f} ms (min {min(times_ms):.2f}, max {max(times_ms):.2f})"
        ),
    }

