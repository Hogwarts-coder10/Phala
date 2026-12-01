// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 V SS Karthik

#include <gtest/gtest.h>

#include "phala/version.hpp"

TEST(PhalaCoreTest, ReturnsExpectedVersion) {
    EXPECT_EQ(phala::core_version(), "0.1.0");
}

TEST(PhalaCoreTest, CompiledWithCpp20OrLater) {
    EXPECT_GE(phala::cpp_standard(), 202002L);
}
