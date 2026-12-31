# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""
Phala optional GPU management layer (M31: registry & resolver).
"""

from phala_gpu.registry import (
    ALLOWLISTED_PACKAGES,
    BackendDescriptor,
    BackendEntry,
    EXPECTED_ABI_VERSION,
    PLANNED_BACKENDS,
    discover_registry,
    load_plugin_descriptor,
    validate_descriptor,
    version_in_range,
)

from phala_gpu.resolver import ResolutionResult, resolve_backend

from phala_gpu.installer import (
    DEFAULT_VERSION_SPECS,
    InstallPlan,
    InstallResult,
    build_install_plan,
    build_uninstall_plan,
    format_plan,
    install_backend,
    is_externally_managed,
    is_in_virtualenv,
    uninstall_backend,
)

from phala_gpu.diagnostics import (
    collect_doctor_payload,
    collect_info,
    validate_schema_v1,
)

__all__ = [
    "ALLOWLISTED_PACKAGES",
    "BackendDescriptor",
    "BackendEntry",
    "EXPECTED_ABI_VERSION",
    "PLANNED_BACKENDS",
    "ResolutionResult",
    "discover_registry",
    "load_plugin_descriptor",
    "resolve_backend",
    "validate_descriptor",
    "version_in_range",
    "DEFAULT_VERSION_SPECS",
    "InstallPlan",
    "InstallResult",
    "build_install_plan",
    "build_uninstall_plan",
    "format_plan",
    "install_backend",
    "is_externally_managed",
    "is_in_virtualenv",
    "uninstall_backend",
    "collect_doctor_payload",
    "collect_info",
    "validate_schema_v1",
]
