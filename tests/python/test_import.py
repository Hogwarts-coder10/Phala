# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 V SS Karthik

"""M0 smoke tests verifying Python packaging and C++20 nanobind integration."""

import phala
from phala import _core


def test_import_phala() -> None:
    assert phala.__version__ == "0.1.0"


def test_import_core_extension() -> None:
    assert hasattr(_core, "core_version")
    assert hasattr(_core, "cpp_standard")


def test_call_cpp_core_functions() -> None:
    assert phala.core_version() == "0.1.0"
    assert _core.core_version() == "0.1.0"
    assert phala.cpp_standard() >= 202002
