// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 V SS Karthik

#include <nanobind/nanobind.h>
#include <nanobind/stl/string_view.h>

#include "phala/version.hpp"


NB_MODULE(_core, m) {
    m.doc() = "C++20 computational core bindings for Phala.";

    m.def(
        "core_version",
        &phala::core_version,
        "Return the semantic version string of the phala_core C++ library."
    );

    m.def(
        "cpp_standard",
        &phala::cpp_standard,
        "Return the C++ standard value (__cplusplus) used to compile phala_core."
    );
}
