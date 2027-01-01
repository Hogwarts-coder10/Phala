# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik
#
"""
Phala Vulkan backend plugin (ABI v1).
"""

from __future__ import annotations

from typing import Any

__version__ = "0.1.0"
ABI_VERSION = 1


def probe() -> dict[str, Any]:
    from phala_backend_vulkan import _native

    return _native.probe()


def initialize() -> dict[str, Any]:
    from phala_backend_vulkan import _native

    return _native.initialize()


def run_self_test() -> dict[str, Any]:
    from phala_backend_vulkan import _native

    return _native.run_self_test()


def shutdown() -> None:
    from phala_backend_vulkan import _native

    _native.shutdown()


def register() -> dict[str, Any]:
    """
    Return the M31 backend descriptor for `phala.gpu_backends` discovery.
    """
    return {
        "backend_id": "vulkan",
        "package_name": "phala-backend-vulkan",
        "package_version": __version__,
        "phala_version_range": ">=0.4.0,<1.0.0",
        "runtime_version_range": ">=1.0.0,<2.0.0",
        "abi_version": ABI_VERSION,
        "probe": probe,
        "initialize": initialize,
    }


__all__ = [
    "ABI_VERSION",
    "__version__",
    "initialize",
    "probe",
    "register",
    "run_self_test",
    "shutdown",
]

