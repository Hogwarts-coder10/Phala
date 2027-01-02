# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""
`phala gpu` subcommands (M29 foundation).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from typing import Any

from phala import _gpu_discovery as discovery

INSTALL_HINT = 'Install the GPU extra first: pip install "phala[gpu]"'


def _emit_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")


def _print_gpu_extra_hint(command: str) -> int:
    sys.stderr.write(
        f"Command 'phala gpu {command}' requires the optional GPU extra.\n"
        f"{INSTALL_HINT}\n"
    )
    return 1

def _format_backend_status(entry: dict[str, Any]) -> str:
    status = entry["status"]
    reason = entry.get("reason_code")
    if status == "planned":
        return "Planned (not shipped)"
    if status == "error":
        return f"Error ({reason})"
    if status == "compatible":
        if entry.get("installed"):
            return f"Compatible (installed {entry.get('version') or 'unknown'})"
        return "Compatible (backend not installed)"
    if status == "incompatible":
        return f"Incompatible ({reason})"
    if not entry.get("installed"):
        return f"Runtime missing ({reason})" if reason else "Not installed"
    return f"Installed ({entry.get('version') or 'unknown'})"


def cmd_detect(args: argparse.Namespace) -> int:
    payload = discovery.build_detect_payload()
    if args.json:
        _emit_json(payload)
        return 0

    print("Phala — GPU Hardware Discovery")
    devices = payload["devices"]
    if not devices:
        print("No GPU devices detected.")
    else:
        for idx, dev in enumerate(devices):
            print(f"Device {idx}: {dev['name']}")
            print(f"  Vendor: {dev['vendor'].capitalize()}")
            integrated = dev.get("integrated")
            if integrated is True:
                print("  Type:   Integrated")
            elif integrated is False:
                print("  Type:   Discrete")
            else:
                print("  Type:   Unknown")
            shared = dev.get("shared_memory")
            if shared is True:
                print("  Memory: Shared")
            elif shared is False:
                print("  Memory: Dedicated")
            bdf = dev["identity"].get("pci_bdf")
            if bdf:
                print(f"  PCI:    {bdf}")
            vk_caps = dev.get("capabilities", {}).get("vulkan")
            if vk_caps:
                print(f"  Vulkan: fp32={vk_caps['fp32']}, fp64={vk_caps['fp64']}")

    print("\nBackend compatibility:")
    for backend in payload["backends"]:
        print(f"  {backend['id']:<8} {_format_backend_status(backend)}")

    rec = payload.get("recommendation")
    if rec:
        print(f"\nRecommended backend: {rec['backend']}")
    print(f"{INSTALL_HINT}")
    return 0



def cmd_list(_args: argparse.Namespace) -> int:
    print("Phala — GPU Backends")
    for backend in discovery.list_backends():
        pkg = backend.get("package") or "-"
        ver = backend.get("version") or "-"
        print(
            f"  {backend['id']:<8} status={backend['status']:<15} "
            f"package={pkg} version={ver}"
        )
    return 0


def cmd_test(args: argparse.Namespace) -> int:
    if not discovery.has_gpu_extra():
        return _print_gpu_extra_hint("test")

    from phala_gpu.diagnostics import run_gpu_test
    result = run_gpu_test(backend_id=args.backend)
    if args.json:
        _emit_json(result)
        return 0 if result["ok"] else 1

    label = result["status"].upper().replace("_"," ")
    stream = sys.stdout if result["ok"] else sys.stderr
    stream.write(f"{label} {result['backend']}: {result['message']}\n")
    return 0 if result["ok"] else 1


def cmd_benchmark(args: argparse.Namespace) -> int:
    if not discovery.has_gpu_extra():
        return _print_gpu_extra_hint("benchmark")

    from phala_gpu.diagnostics import run_gpu_benchmark

    result = run_gpu_benchmark(
        backend_id=args.backend,
        warmup=args.warmup,
        iters=args.iters,
    )
    if args.json:
        _emit_json(result)
        return 0 if result["ok"] else 1

    label = result["status"].upper().replace("_", " ")
    stream = sys.stdout if result["ok"] else sys.stderr
    stream.write(f"[{label}] {result['backend']}: {result['message']}\n")
    return 0 if result["ok"] else 1

def cmd_setup(args: argparse.Namespace) -> int:
    if args.backend in discovery.PLANNED_BACKENDS:
        sys.stderr.write(
            f"Backend '{args.backend}' is planned and not shipped in this release.\n"
        )
        return 1
    if not discovery.has_gpu_extra():
        return _print_gpu_extra_hint("setup")

    from phala_gpu import discover_registry, install_backend, resolve_backend

    payload = discovery.build_detect_payload()
    devices = payload["devices"]
    reg = discover_registry()
    resolution = resolve_backend(
        devices,
        requested_backend=args.backend,
        registry=reg,
        os_name=platform.system().lower(),
    )
    device_name = devices[0]["name"] if devices else None
    result = install_backend(
        resolution,
        device_name=device_name,
        dry_run=args.dry_run,
    )
    stream = sys.stdout if result.ok else sys.stderr
    stream.write(result.message + "\n")
    return 0 if result.ok else 1


def cmd_remove(args: argparse.Namespace) -> int:
    if args.backend in discovery.PLANNED_BACKENDS:
        sys.stderr.write(
            f"Backend '{args.backend}' is planned and not shipped in this release.\n"
        )
        return 1
    if not discovery.has_gpu_extra():
        return _print_gpu_extra_hint("remove")

    from phala_gpu import uninstall_backend

    result = uninstall_backend(args.backend, dry_run=args.dry_run)
    stream = sys.stdout if result.ok else sys.stderr
    stream.write(result.message + "\n")
    return 0 if result.ok else 1


def cmd_info(_args: argparse.Namespace) -> int:
    if not discovery.has_gpu_extra():
        print("Phala — Environment Info")
        print(f"  Phala version: {discovery.get_phala_version()}")
        print(f"  Python:        {platform.python_version()}")
        print(f"  Platform:      {platform.platform()}")
        print("  phala-gpu:     not installed")
        print("\nBackends:")
        for backend in discovery.list_backends():
            print(f"  {backend['id']:<8} {_format_backend_status(backend)}")
        return 0

    from phala_gpu import collect_info

    info = collect_info()
    print("Phala — Environment Info")
    print(f"  Phala version: {info['phala_version']}")
    print(f"  Python:        {info['python_version']}")
    print(f"  Platform:      {info['platform']}")
    print(f"  phala-gpu:     installed (ABI v{info['expected_abi_version']})")
    print(f"  Devices:       {len(info['devices'])}")
    print("\nBackends:")
    for backend in info["backends"]:
        print(f"  {backend['id']:<8} {_format_backend_status(backend)}")
    res = info["resolution"]
    print(f"\nResolver: {res['status']} ({res['reason_code']})")
    for reason in res["reasons"]:
        print(f"  - {reason}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    if discovery.has_gpu_extra():
        from phala_gpu import collect_doctor_payload

        payload = collect_doctor_payload()
    else:
        payload = discovery.build_doctor_payload()

    has_failure = any(c["status"] == "fail" for c in payload["checks"])
    if args.json:
        _emit_json(payload)
        return 1 if has_failure else 0

    print("Phala — GPU Doctor")
    for check in payload["checks"]:
        label = check["status"].upper().replace("_", " ")
        print(f"  [{label:<10}] {check['name']}: {check['message']}")
    return 1 if has_failure else 0

def register_subparser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    gpu_parser = subparsers.add_parser(
        "gpu",
        help="GPU discovery, diagnostics and optional backend management.",
    )
    gpu_sub = gpu_parser.add_subparsers(dest="gpu_command", required=True)

    p_detect = gpu_sub.add_parser("detect", help="Discover GPU hardware and backends.")
    p_detect.add_argument("--json", action="store_true", help="Emit schema v1 JSON.")
    p_detect.set_defaults(handler=cmd_detect)

    p_info = gpu_sub.add_parser("info", help="Show device and runtime information.")
    p_info.set_defaults(handler=cmd_info)

    p_list = gpu_sub.add_parser("list", help="List supported and planned backends.")
    p_list.set_defaults(handler=cmd_list)

    p_doctor = gpu_sub.add_parser("doctor", help="Diagnose GPU environment health.")
    p_doctor.add_argument("--json", action="store_true", help="Emit schema v1 JSON.")
    p_doctor.set_defaults(handler=cmd_doctor)

    p_setup = gpu_sub.add_parser("setup", help="Resolve and install a backend.")
    p_setup.add_argument(
        "--backend",
        choices=discovery.ALL_BACKENDS,
        default=None,
        help="Explicit backend override.",
    )
    p_setup.add_argument(
        "--dry-run",
        action="store_true",
        help="Show installation plan without modifying the environment.",
    )
    p_setup.set_defaults(handler=cmd_setup)

    p_test = gpu_sub.add_parser("test", help="Validate GPU execution correctness.")
    p_test.add_argument(
        "--backend",
        choices=discovery.ALL_BACKENDS,
        default="vulkan",
        help="Backend to test (default: vulkan).",
    )
    p_test.add_argument("--json", action="store_true", help="Emit JSON result.")
    p_test.set_defaults(handler=cmd_test)

    p_bench = gpu_sub.add_parser("benchmark", help="Benchmark GPU operations.")
    p_bench.add_argument(
        "--backend",
        choices=discovery.ALL_BACKENDS,
        default="vulkan",
        help="Backend to benchmark (default: vulkan).",
    )
    p_bench.add_argument("--warmup", type=int, default=2, help="Warmup iterations.")
    p_bench.add_argument("--iters", type=int, default=10, help="Timed iterations.")
    p_bench.add_argument("--json", action="store_true", help="Emit JSON result.")
    p_bench.set_defaults(handler=cmd_benchmark)

    p_remove = gpu_sub.add_parser("remove", help="Uninstall an optional backend.")
    p_remove.add_argument(
        "--backend",
        choices=discovery.ALL_BACKENDS,
        default="vulkan",
        help="Backend to remove (default: vulkan).",
    )
    p_remove.add_argument(
        "--dry-run",
        action="store_true",
        help="Show uninstall plan without modifying the environment.",
    )
    p_remove.set_defaults(handler=cmd_remove)

