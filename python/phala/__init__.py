# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 V SS Karthik

"""Phala: From-scratch Reinforcement Learning library."""

from phala import _core

__version__ = "0.1.0"


def core_version() -> str:
    """Return the version string reported by the C++20 core library."""
    return _core.core_version()


def cpp_standard() -> int:
    """Return the C++ standard macro value used to build phala_core."""
    return _core.cpp_standard()


__all__ = [
    "__version__",
    "core_version",
    "cpp_standard",
]
