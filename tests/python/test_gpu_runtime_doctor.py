# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""
M37 tests for live Vulkan runtime checks in `phala gpu doctor`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

_PKG_ROOT = Path(__file__).resolve().parents[2] / "packages" / "phala-gpu"
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from phala import _gpu_discovery as discovery  # noqa: E402
from phala.cli import main  # noqa: E402
from phala_gpu import diagnostics  # noqa: E402


def _fake_registry(installed: bool = True, status: str = "available") -> dict:
    return {
        "vulkan": SimpleNamespace(
            installed=installed,
            status=status,
            package_name="phala-backend-vulkan",
            version="0.1.0",
            reason_code=None,
        )
    }


def test_doctor_reports_pass_when_vulkan_self_test_succeeds() -> None:
    fake_plugin = SimpleNamespace(
        probe=mock.Mock(return_value={"ok": True, "abi_version": 1, "error": None}),
        run_self_test=mock.Mock(
            return_value={"ok": True, "max_abs_err": 0.0, "reason_code": None, "error": None}
        ),
        shutdown=mock.Mock(),
    )
    with (
        mock.patch.object(diagnostics, "discover_registry", return_value=_fake_registry()),
        mock.patch.dict(sys.modules, {"phala_backend_vulkan": fake_plugin}),
    ):
        payload = diagnostics.collect_doctor_payload()

    ok, errs = diagnostics.validate_schema_v1(payload)
    assert ok is True, errs
    statuses = {c["name"]: c["status"] for c in payload["checks"]}
    assert statuses["memory_allocation"] == "pass"
    assert statuses["kernel_execution"] == "pass"
    fake_plugin.shutdown.assert_called_once()


def test_doctor_keeps_not_tested_when_probe_fails_headless() -> None:
    fake_plugin = SimpleNamespace(
        probe=mock.Mock(
            return_value={
                "ok": False,
                "reason_code": "VULKAN_PROBE_FAILED",
                "error": "No Vulkan physical devices found",
            }
        ),
        run_self_test=mock.Mock(),
        shutdown=mock.Mock(),
    )
    with (
        mock.patch.object(diagnostics, "discover_registry", return_value=_fake_registry()),
        mock.patch.dict(sys.modules, {"phala_backend_vulkan": fake_plugin}),
    ):
        payload = diagnostics.collect_doctor_payload()

    ok, errs = diagnostics.validate_schema_v1(payload)
    assert ok is True, errs
    statuses = {c["name"]: c["status"] for c in payload["checks"]}
    assert statuses["memory_allocation"] == "not_tested"
    assert statuses["kernel_execution"] == "not_tested"
    fake_plugin.run_self_test.assert_not_called()


def test_doctor_reports_fail_when_self_test_fails() -> None:
    fake_plugin = SimpleNamespace(
        probe=mock.Mock(return_value={"ok": True, "abi_version": 1, "error": None}),
        run_self_test=mock.Mock(
            return_value={
                "ok": False,
                "reason_code": "VULKAN_SELF_TEST_FAILED",
                "max_abs_err": 1.0,
                "error": "FP32 vec_add error exceeded tolerance",
            }
        ),
        shutdown=mock.Mock(),
    )
    with (
        mock.patch.object(diagnostics, "discover_registry", return_value=_fake_registry()),
        mock.patch.dict(sys.modules, {"phala_backend_vulkan": fake_plugin}),
    ):
        payload = diagnostics.collect_doctor_payload()

    statuses = {c["name"]: c["status"] for c in payload["checks"]}
    assert statuses["memory_allocation"] == "fail"
    assert statuses["kernel_execution"] == "fail"
    fake_plugin.shutdown.assert_called_once()


def test_cli_doctor_json_live_output(capsys: pytest.CaptureFixture[str]) -> None:
    with mock.patch.object(discovery, "has_gpu_extra", return_value=True):
        rc = main(["gpu", "doctor", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    ok, errs = diagnostics.validate_schema_v1(data)
    assert ok is True, errs

