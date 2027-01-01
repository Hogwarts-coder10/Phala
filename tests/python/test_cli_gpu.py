# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik
"""Unit tests for M29 CLI foundation and stdlib-only GPU discovery stub."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest import mock

import pytest

from phala import _gpu_discovery as discovery
from phala.cli import main

REQUIRED_SCHEMA_KEYS = {
    "schema_version",
    "phala_version",
    "backend_abi_version",
    "command",
    "devices",
    "backends",
    "checks",
    "recommendation",
}

def test_doctor_json_schema_v1_cpu_only(capsys: pytest.CaptureFixture[str]) -> None:
    with mock.patch("phala_gpu.diagnostics.discover_registry", return_value={}):
        rc = main(["gpu", "doctor", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    data = json.loads(captured.out)
    assert set(data.keys()) >= REQUIRED_SCHEMA_KEYS
    assert data["schema_version"] == 1
    assert data["command"] == "doctor"
    statuses = {c["name"]: c["status"] for c in data["checks"]}
    assert statuses["cpu_core"] == "pass"
    assert statuses["hardware_discovery"] in {"pass", "warn"}
    assert statuses["memory_allocation"] == "not_tested"
    assert statuses["kernel_execution"] == "not_tested"

def test_detect_json_schema_v1_cpu_only(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["gpu", "detect", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    data = json.loads(captured.out)
    assert set(data.keys()) >= REQUIRED_SCHEMA_KEYS
    assert data["schema_version"] == 1
    assert data["command"] == "detect"
    assert data["backend_abi_version"] is None
    assert isinstance(data["devices"], list)
    assert data["recommendation"] is None or data["recommendation"]["backend"] == "vulkan"
    ids = {b["id"] for b in data["backends"]}
    assert ids == {"vulkan", "cuda", "hip", "sycl"}



@pytest.mark.parametrize("subcmd", ["detect", "info", "list", "doctor"])
def test_cpu_only_commands_succeed(
    subcmd: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["gpu", subcmd]) == 0
    assert capsys.readouterr().out.strip()


@pytest.mark.parametrize("subcmd", ["setup", "test", "benchmark", "remove"])
def test_gpu_extra_commands_hint_when_missing(
    subcmd: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with mock.patch.object(discovery, "has_gpu_extra", return_value=False):
        rc = main(["gpu", subcmd])
    assert rc == 1
    captured = capsys.readouterr()
    assert 'pip install "phala[gpu]"' in captured.err


def test_setup_rejects_planned_backend(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["gpu", "setup", "--backend", "cuda"])
    assert rc == 1
    assert "planned" in capsys.readouterr().err.lower()


def test_invalid_usage_exits_2() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["gpu", "nonexistent"])
    assert exc.value.code == 2


def test_lazy_entry_points_never_called_and_duplicates_flagged() -> None:
    def _fail_load() -> None:
        raise AssertionError("ep.load() must not be called during discovery")

    ep1 = SimpleNamespace(name="vulkan", load=_fail_load)
    ep2 = SimpleNamespace(name="vulkan", load=_fail_load)
    with mock.patch.object(
        discovery.metadata, "entry_points", return_value=[ep1, ep2]
    ):
        backends = discovery.list_backends()
        vulkan = next(b for b in backends if b["id"] == "vulkan")
        assert vulkan["status"] == "error"
        assert vulkan["reason_code"] == "DUPLICATE_BACKEND_ID"

