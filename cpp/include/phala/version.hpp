// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 V SS Karthik

#pragma once

#include <string_view>

namespace phala {
    /// Retuns the semantic version string of C++20 core library.
    [[nodiscard]] std::string_view core_version() noexcept;

    /// Retuns the C++ Standard year value used to compile phala_core (e.g 202002L).
    [[nodiscard]] constexpr long cpp_standard() noexcept{
        return __cplusplus;
    }

} // namespace phala


