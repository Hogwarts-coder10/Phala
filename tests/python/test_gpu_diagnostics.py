# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik
"""Unit tests for M33 extended diagnostics and schema v1 validation."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest import mock

import pytest

_PKG_ROOT = Path(__file__).resolve().parents[2] / "packages" / "phala-gpu"
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from phala import _gpu_discovery as discovery  # noqa: E402
from phala.cli import main  # noqa: E402
from phala_gpu import diagnostics  # noqa: E402


def test_doctor_keeps_alloc_and_kernel_not_tested() -> None:
    with mock.patch.object(diagnostics, "discover_registry", return_value={}):
        payload = diagnostics.collect_doctor_payload()
    statuses = {c["name"]: c["status"] for c in payload["checks"]}
    assert statuses["memory_allocation"] == "not_tested"
    assert statuses["kernel_execution"] == "not_tested"


def test_validate_schema_v1_accepts_detect_and_doctor() -> None:
    detect_payload = discovery.build_detect_payload()
    ok, errs = diagnostics.validate_schema_v1(detect_payload)
    assert ok is True, errs

    doctor_payload = diagnostics.collect_doctor_payload()
    ok_doc, errs_doc = diagnostics.validate_schema_v1(doctor_payload)
    assert ok_doc is True, errs_doc


def test_validate_schema_v1_rejects_bad_version_and_status() -> None:
    bad = discovery.build_detect_payload()
    bad["schema_version"] = 2
    bad["checks"] = [{"name": "x", "status": "bogus", "reason_code": None, "message": ""}]
    ok, errs = diagnostics.validate_schema_v1(bad)
    assert ok is False
    assert len(errs) >= 2


def test_cli_doctor_json_with_gpu_extra(capsys: pytest.CaptureFixture[str]) -> None:
    with mock.patch.object(discovery, "has_gpu_extra", return_value=True):
        rc = main(["gpu", "doctor", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    data = json.loads(captured.out)
    ok, errs = diagnostics.validate_schema_v1(data)
    assert ok is True, errs
    assert any(c["name"] == "backend_resolver" for c in data["checks"])


def test_cli_info_with_gpu_extra(capsys: pytest.CaptureFixture[str]) -> None:
    with mock.patch.object(discovery, "has_gpu_extra", return_value=True):
        rc = main(["gpu", "info"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "ABI v1" in out
    assert "Resolver:" in out

