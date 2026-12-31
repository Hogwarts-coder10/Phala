# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik
#
"""
Safe, PEP 668-compliant backend installer (Draft 0.2 / M32).

All subprocess calls use argument lists (never shell=True) targeting the
current interpreter (`sys.executable -m pip`). Never bypasses externally
managed environments or installs system drivers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import subprocess
import sys
import sysconfig
from typing import Callable

from phala_gpu.registry import (
    ALLOWLISTED_PACKAGES,
    PLANNED_BACKENDS,
    discover_registry,
)
from phala_gpu.resolver import ResolutionResult

# Provisional compatibility constraint for the initial Vulkan package.
# Final published pins will be locked in M34.
DEFAULT_VERSION_SPECS: dict[str, str] = {
    "vulkan": "phala-backend-vulkan>=0.1.0,<0.2.0",
}


@dataclass(frozen=True)
class InstallPlan:
    """Immutable installation or removal plan shown before approval."""

    action: str  # "install" | "uninstall"
    backend_id: str
    package_name: str
    package_spec: str
    command: tuple[str, ...]
    device_name: str | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class InstallResult:
    """Structured outcome of an install/uninstall attempt."""

    ok: bool
    status: str  # "dry_run" | "cancelled" | "installed" | "uninstalled" | "blocked" | "error"
    reason_code: str | None
    message: str
    plan: InstallPlan | None = None
    probe_ok: bool | None = None


def is_in_virtualenv() -> bool:
    """Return True when running inside a venv/virtualenv."""
    if sys.prefix != sys.base_prefix:
        return True
    return hasattr(sys, "real_prefix")


def is_externally_managed() -> bool:
    """Detect PEP 668 EXTERNALLY-MANAGED marker outside a virtual environment."""
    if is_in_virtualenv():
        return False
    stdlib_dir = sysconfig.get_path("stdlib")
    if not stdlib_dir:
        return False
    return (Path(stdlib_dir) / "EXTERNALLY-MANAGED").is_file()


def _pep668_message(action: str) -> str:
    return (
        f"Refusing to {action} into an externally managed Python environment (PEP 668).\n"
        "Create and activate a virtual environment first, then re-run:\n"
        "  python -m venv .venv\n"
        "  source .venv/bin/activate\n"
        '  pip install phala "phala[gpu]"'
    )


def build_install_plan(
    backend_id: str,
    *,
    device_name: str | None = None,
    version_spec: str | None = None,
) -> tuple[InstallPlan | None, str | None]:
    """Build a `sys.executable -m pip install` plan for an allowlisted backend."""
    bid = backend_id.strip().lower()
    if bid in PLANNED_BACKENDS:
        return None, "BACKEND_PLANNED_NOT_SHIPPED"
    pkg_name = ALLOWLISTED_PACKAGES.get(bid)
    if pkg_name is None:
        return None, "UNKNOWN_BACKEND"

    spec = version_spec or DEFAULT_VERSION_SPECS.get(bid, pkg_name)
    # Only allow specs that start with the exact allowlisted package name.
    if not spec.startswith(pkg_name):
        return None, "PACKAGE_NOT_ALLOWLISTED"

    cmd = (sys.executable, "-m", "pip", "install", spec)
    return (
        InstallPlan(
            action="install",
            backend_id=bid,
            package_name=pkg_name,
            package_spec=spec,
            command=cmd,
            device_name=device_name,
            notes=(
                f"Target Python: {sys.executable}",
                "System drivers are never installed automatically.",
            ),
        ),
        None,
    )


def build_uninstall_plan(backend_id: str) -> tuple[InstallPlan | None, str | None]:
    """Build a `sys.executable -m pip uninstall` plan for an allowlisted backend."""
    bid = backend_id.strip().lower()
    if bid in PLANNED_BACKENDS:
        return None, "BACKEND_PLANNED_NOT_SHIPPED"
    pkg_name = ALLOWLISTED_PACKAGES.get(bid)
    if pkg_name is None:
        return None, "UNKNOWN_BACKEND"

    cmd = (sys.executable, "-m", "pip", "uninstall", "-y", pkg_name)
    return (
        InstallPlan(
            action="uninstall",
            backend_id=bid,
            package_name=pkg_name,
            package_spec=pkg_name,
            command=cmd,
            notes=(f"Target Python: {sys.executable}",),
        ),
        None,
    )


def format_plan(plan: InstallPlan) -> str:
    """Format an installation/removal plan for terminal display."""
    lines: list[str] = []
    if plan.device_name:
        lines.append(f"Detected GPU: {plan.device_name}")
    lines.append(f"Backend:      {plan.backend_id}")
    if plan.action == "install":
        lines.append(f"Install:      {plan.package_spec}")
    else:
        lines.append(f"Uninstall:    {plan.package_name}")
    lines.append(f"Command:      {' '.join(plan.command)}")
    for note in plan.notes:
        lines.append(f"Note:         {note}")
    return "\n".join(lines)


def _default_confirm(prompt: str) -> bool:
    try:
        answer = input(prompt)
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() in {"y", "yes"}


def _default_run(cmd: tuple[str, ...]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(cmd), text=True, capture_output=True, check=False)


def reprobe_in_subprocess(
    *,
    run_fn: Callable[[tuple[str, ...]], subprocess.CompletedProcess[str]] | None = None,
) -> bool:
    """Re-probe GPU discovery in a fresh Python process after installation."""
    runner = run_fn or _default_run
    proc = runner((sys.executable, "-m", "phala.cli", "gpu", "detect", "--json"))
    return proc.returncode == 0


def install_backend(
    resolution: ResolutionResult,
    *,
    device_name: str | None = None,
    dry_run: bool = False,
    confirm_fn: Callable[[str], bool] | None = None,
    run_fn: Callable[[tuple[str, ...]], subprocess.CompletedProcess[str]] | None = None,
    output_fn: Callable[[str], None] = print,
) -> InstallResult:
    """Execute a resolved backend installation with approval and PEP 668 checks."""
    if resolution.status == "planned":
        return InstallResult(
            ok=False,
            status="blocked",
            reason_code=resolution.reason_code,
            message=f"Backend '{resolution.backend}' is planned and not shipped in this release.",
        )
    if resolution.status != "compatible" or not resolution.backend:
        reason = "; ".join(resolution.reasons) or resolution.reason_code
        return InstallResult(
            ok=False,
            status="blocked",
            reason_code=resolution.reason_code,
            message=f"Cannot install backend: {reason}",
        )

    plan, err = build_install_plan(resolution.backend, device_name=device_name)
    if err or plan is None:
        return InstallResult(
            ok=False,
            status="blocked",
            reason_code=err,
            message=f"Backend '{resolution.backend}' cannot be installed ({err}).",
        )

    output_fn(format_plan(plan))

    if dry_run:
        return InstallResult(
            ok=True,
            status="dry_run",
            reason_code="DRY_RUN",
            message="Dry run complete. Environment was not modified.",
            plan=plan,
        )

    if is_externally_managed():
        return InstallResult(
            ok=False,
            status="blocked",
            reason_code="EXTERNALLY_MANAGED_ENVIRONMENT",
            message=_pep668_message("install"),
            plan=plan,
        )

    confirm = confirm_fn or _default_confirm
    if not confirm("Proceed with installation? [y/N] "):
        return InstallResult(
            ok=True,
            status="cancelled",
            reason_code="USER_CANCELLED",
            message="Installation cancelled. Environment was not modified.",
            plan=plan,
        )

    runner = run_fn or _default_run
    proc = runner(plan.command)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        return InstallResult(
            ok=False,
            status="error",
            reason_code="PIP_INSTALL_FAILED",
            message=f"pip install failed (exit {proc.returncode})."
            + (f"\n{detail}" if detail else ""),
            plan=plan,
            probe_ok=False,
        )

    probe_ok = reprobe_in_subprocess(run_fn=runner)
    if not probe_ok:
        return InstallResult(
            ok=False,
            status="error",
            reason_code="POST_INSTALL_PROBE_FAILED",
            message=(
                f"Installed '{plan.package_spec}', but fresh-process re-probe failed. "
                "Backend is not reported as ready."
            ),
            plan=plan,
            probe_ok=False,
        )

    return InstallResult(
        ok=True,
        status="installed",
        reason_code="INSTALLED_PENDING_RUNTIME_VALIDATION",
        message=(
            f"Installed '{plan.package_spec}' and re-probe succeeded. "
            "Run 'phala gpu doctor' to verify diagnostics."
        ),
        plan=plan,
        probe_ok=True,
    )


def uninstall_backend(
    backend_id: str,
    *,
    dry_run: bool = False,
    confirm_fn: Callable[[str], bool] | None = None,
    run_fn: Callable[[tuple[str, ...]], subprocess.CompletedProcess[str]] | None = None,
    output_fn: Callable[[str], None] = print,
) -> InstallResult:
    """Uninstall an allowlisted optional backend with explicit approval."""
    plan, err = build_uninstall_plan(backend_id)
    if err or plan is None:
        return InstallResult(
            ok=False,
            status="blocked",
            reason_code=err,
            message=f"Backend '{backend_id}' cannot be removed ({err}).",
        )

    reg = discover_registry()
    entry = reg.get(plan.backend_id)
    if entry is None or not entry.installed:
        return InstallResult(
            ok=True,
            status="blocked",
            reason_code="BACKEND_NOT_INSTALLED",
            message=f"Backend package '{plan.package_name}' is not installed.",
            plan=plan,
        )

    output_fn(format_plan(plan))

    if dry_run:
        return InstallResult(
            ok=True,
            status="dry_run",
            reason_code="DRY_RUN",
            message="Dry run complete. Environment was not modified.",
            plan=plan,
        )

    if is_externally_managed():
        return InstallResult(
            ok=False,
            status="blocked",
            reason_code="EXTERNALLY_MANAGED_ENVIRONMENT",
            message=_pep668_message("uninstall"),
            plan=plan,
        )

    confirm = confirm_fn or _default_confirm
    if not confirm(f"Proceed with uninstalling {plan.package_name}? [y/N] "):
        return InstallResult(
            ok=True,
            status="cancelled",
            reason_code="USER_CANCELLED",
            message="Uninstall cancelled. Environment was not modified.",
            plan=plan,
        )

    runner = run_fn or _default_run
    proc = runner(plan.command)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        return InstallResult(
            ok=False,
            status="error",
            reason_code="PIP_UNINSTALL_FAILED",
            message=f"pip uninstall failed (exit {proc.returncode})."
            + (f"\n{detail}" if detail else ""),
            plan=plan,
        )

    return InstallResult(
        ok=True,
        status="uninstalled",
        reason_code="UNINSTALLED",
        message=f"Uninstalled '{plan.package_name}'.",
        plan=plan,
    )

