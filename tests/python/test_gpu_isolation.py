# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik
"""M34 tests verifying CPU-only isolation and zero eager GPU imports."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from phala import _gpu_discovery as discovery


def test_import_phala_does_not_import_phala_gpu() -> None:
    code = (
        "import json, sys, phala; "
        "print(json.dumps('phala_gpu' in sys.modules))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout.strip()) is False


def test_cli_detect_json_subprocess_does_not_import_phala_gpu() -> None:
    code = "\n".join(
        [
            "import contextlib, io, json, sys",
            "from phala.cli import main",
            "buf = io.StringIO()",
            "with contextlib.redirect_stdout(buf):",
            "    rc = main(['gpu', 'detect', '--json'])",
            "assert rc == 0",
            "data = json.loads(buf.getvalue())",
            "assert data['schema_version'] == 1",
            "print(json.dumps('phala_gpu' in sys.modules))",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout.strip()) is False


def test_python_m_phala_cli_version_works() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "phala.cli", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip().startswith("phala ")


def test_discovery_never_calls_entry_point_load() -> None:
    def _boom() -> None:
        raise AssertionError("ep.load() must never be called during discovery")

    ep = SimpleNamespace(name="vulkan", load=_boom)
    with mock.patch.object(discovery.metadata, "entry_points", return_value=[ep]):
        payload = discovery.build_detect_payload()
    assert payload["schema_version"] == 1


def test_packaging_artifacts_present() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    assert (repo_root / "docs" / "architecture" / "gpu" / "packaging.md").is_file()
    assert (repo_root / "docs" / "architecture" / "gpu" / "schema-v1.json").is_file()
    assert (repo_root / "cpp" / "include" / "phala" / "runtime" / "abi.h").is_file()
    assert (repo_root / "packages" / "phala-gpu" / "pyproject.toml").is_file()

