# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik
#
"""
Unit tests for M32 PEP 668-compliant installer and CLI wiring.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from unittest import mock

import pytest

_PKG_ROOT = Path(__file__).resolve().parents[2] / "packages" / "phala-gpu"
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from phala import _gpu_discovery as discovery  # noqa: E402
from phala.cli import main  # noqa: E402
from phala_gpu import installer, registry, resolver  # noqa: E402


def _vulkan_resolution(status: str = "compatible", backend: str = "vulkan") -> resolver.ResolutionResult:
    return resolver.ResolutionResult(
        status=status,
        backend=backend,
        package_name="phala-backend-vulkan" if backend == "vulkan" else None,
        installed=False,
        reason_code="VULKAN_GPU_DETECTED",
        reasons=("Hardware Vulkan GPU detected.",),
    )


def test_install_dry_run_never_runs_pip() -> None:
    runner = mock.Mock()
    output: list[str] = []
    res = installer.install_backend(
        _vulkan_resolution(),
        device_name="Intel(R) Arc(tm) Graphics (MTL)",
        dry_run=True,
        run_fn=runner,
        output_fn=output.append,
    )
    assert res.ok is True
    assert res.status == "dry_run"
    assert runner.call_count == 0
    assert "phala-backend-vulkan" in "\n".join(output)


def test_install_cancel_leaves_env_unchanged() -> None:
    runner = mock.Mock()
    with mock.patch.object(installer, "is_externally_managed", return_value=False):
        res = installer.install_backend(
            _vulkan_resolution(),
            confirm_fn=lambda _p: False,
            run_fn=runner,
            output_fn=lambda _s: None,
        )
    assert res.ok is True
    assert res.status == "cancelled"
    assert runner.call_count == 0


def test_install_blocked_on_pep668_externally_managed() -> None:
    runner = mock.Mock()
    with mock.patch.object(installer, "is_externally_managed", return_value=True):
        res = installer.install_backend(
            _vulkan_resolution(),
            confirm_fn=lambda _p: True,
            run_fn=runner,
            output_fn=lambda _s: None,
        )
    assert res.ok is False
    assert res.status == "blocked"
    assert res.reason_code == "EXTERNALLY_MANAGED_ENVIRONMENT"
    assert "--break-system-packages" not in res.message
    assert "venv" in res.message.lower()
    assert runner.call_count == 0


def test_install_approved_runs_pip_and_reprobes() -> None:
    calls: list[tuple[str, ...]] = []

    def fake_run(cmd: tuple[str, ...]) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return subprocess.CompletedProcess(list(cmd), returncode=0, stdout="", stderr="")

    with mock.patch.object(installer, "is_externally_managed", return_value=False):
        res = installer.install_backend(
            _vulkan_resolution(),
            confirm_fn=lambda _p: True,
            run_fn=fake_run,
            output_fn=lambda _s: None,
        )
    assert res.ok is True
    assert res.status == "installed"
    assert res.probe_ok is True
    assert len(calls) == 2
    assert calls[0][:4] == (sys.executable, "-m", "pip", "install")
    assert calls[1] == (sys.executable, "-m", "phala.cli", "gpu", "detect", "--json")


def test_install_rejects_planned_and_unknown_backends() -> None:
    plan_cuda, err_cuda = installer.build_install_plan("cuda")
    assert plan_cuda is None
    assert err_cuda == "BACKEND_PLANNED_NOT_SHIPPED"

    plan_unk, err_unk = installer.build_install_plan("metal")
    assert plan_unk is None
    assert err_unk == "UNKNOWN_BACKEND"


def test_uninstall_dry_run_and_cancel() -> None:
    runner = mock.Mock()
    fake_reg = {
        "vulkan": registry.BackendEntry(
            backend_id="vulkan",
            status="available",
            installed=True,
            package_name="phala-backend-vulkan",
            version="0.1.0",
            reason_code=None,
            entry_point_count=1,
        )
    }
    with (
        mock.patch.object(installer, "discover_registry", return_value=fake_reg),
        mock.patch.object(installer, "is_externally_managed", return_value=False),
    ):
        res_dry = installer.uninstall_backend("vulkan", dry_run=True, run_fn=runner, output_fn=lambda _s: None)
        assert res_dry.ok is True and res_dry.status == "dry_run"

        res_cancel = installer.uninstall_backend(
            "vulkan", confirm_fn=lambda _p: False, run_fn=runner, output_fn=lambda _s: None
        )
        assert res_cancel.ok is True and res_cancel.status == "cancelled"
    assert runner.call_count == 0


@pytest.mark.skipif(
    not discovery._has_real_vulkan_gpu(discovery.detect_devices()),
    reason="No hardware Vulkan GPU on runner.",
)
def test_cli_setup_dry_run_uses_phala_gpu(capsys: pytest.CaptureFixture[str]) -> None:
    with mock.patch.object(discovery, "has_gpu_extra", return_value=True):
        rc = main(["gpu", "setup", "--backend", "vulkan", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "phala-backend-vulkan" in out
    assert "Dry run complete" in out

def test_cli_setup_dry_run_without_vulkan_gpu(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with (
        mock.patch.object(discovery, "has_gpu_extra", return_value=True),
        mock.patch.object(
            discovery, "build_detect_payload", return_value={"devices": []}
        ),
    ):
        rc = main(["gpu", "setup", "--backend", "vulkan", "--dry-run"])
    assert rc == 1
    assert "No hardware Vulkan GPU device was detected." in capsys.readouterr().err

