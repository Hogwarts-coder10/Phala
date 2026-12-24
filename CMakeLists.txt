cmake_minimum_required(VERSION 3.21)

project(
    phala
    VERSION 0.3.0
    DESCRIPTION "From-scratch Reinforcement Learning library with Python algorithms and C++20 core"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Build options: standalone C++ defaults to Python OFF, Tests ON.
# Python packaging (pyproject.toml) explicitly passes PHALA_BUILD_PYTHON=ON.
option(PHALA_BUILD_PYTHON "Build the phala._core nanobind extension module" OFF)
option(PHALA_BUILD_TESTS "Build C++ unit tests using GoogleTest" ON)

# ------------------------------------------------------------------------------
# Pure C++20 core library (zero Python, NumPy, or nanobind dependencies)
# ------------------------------------------------------------------------------
add_library(phala_core STATIC
    cpp/src/version.cpp
    cpp/src/random/rng.cpp
    cpp/src/env/tabular_mdp.cpp
    cpp/src/env/classic.cpp
    cpp/src/dp/solvers.cpp
    cpp/src/agents/tabular_agents.cpp
    cpp/src/agents/planning_agents.cpp
    cpp/src/agents/trace_agents.cpp
    cpp/src/policies/policy.cpp
    cpp/src/env/continuous.cpp
    cpp/src/features/linear_features.cpp
    cpp/src/agents/linear_agents.cpp
    cpp/src/nn/tensor.cpp
    cpp/src/nn/layers.cpp
    cpp/src/nn/optim.cpp
    cpp/src/replay/buffer.cpp
    cpp/src/replay/prioritized.cpp

)

set_target_properties(phala_core PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(phala_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>
        $<INSTALL_INTERFACE:include>
)

target_compile_options(phala_core
    PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
        $<$<CXX_COMPILER_ID:MSVC>:/W4 /Zc:__cplusplus>
)

# ------------------------------------------------------------------------------
# Standalone C++ unit tests (GoogleTest)
# ------------------------------------------------------------------------------
if(PHALA_BUILD_TESTS)
    enable_testing()

    find_package(GTest CONFIG QUIET)
    if(NOT GTest_FOUND)
        find_package(GTest QUIET)
    endif()

    if(NOT GTest_FOUND)
        include(FetchContent)
        FetchContent_Declare(
            googletest
            URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        )
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(googletest)
    endif()

    add_executable(test_core
        cpp/tests/test_core.cpp
        cpp/tests/test_m1_core.cpp
        cpp/tests/test_m2_env.cpp
        cpp/tests/test_m3_dp.cpp
        cpp/tests/test_m4_agents.cpp
        cpp/tests/test_m5_planning.cpp
        cpp/tests/test_policies.cpp
        cpp/tests/test_m8_traces_planning.cpp
        cpp/tests/test_linear_fa.cpp
        cpp/tests/test_nn.cpp
        cpp/tests/test_replay.cpp
    )

    target_link_libraries(test_core
        PRIVATE
            phala_core
            GTest::gtest_main
    )

    target_compile_options(test_core
        PRIVATE
            $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
            $<$<CXX_COMPILER_ID:MSVC>:/W4 /Zc:__cplusplus>
    )

    include(GoogleTest)
    gtest_discover_tests(test_core)
endif()

# ------------------------------------------------------------------------------
# Optional nanobind Python extension (phala._core)
# ------------------------------------------------------------------------------
if(PHALA_BUILD_PYTHON)
    find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)

    # Locate nanobind's CMake package directory from the active Python environment
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE nanobind_ROOT
        RESULT_VARIABLE nanobind_RESULT
    )
    if(NOT nanobind_RESULT EQUAL 0)
        message(FATAL_ERROR "Failed to locate nanobind CMake directory via '${Python_EXECUTABLE} -m nanobind --cmake_dir'")
    endif()

    find_package(nanobind CONFIG REQUIRED)

    nanobind_add_module(_core
        NB_STATIC
        cpp/src/bindings/module.cpp
        cpp/src/bindings/bind_nn.cpp
        cpp/src/bindings/bind_replay.cpp
    )

    target_link_libraries(_core
        PRIVATE
            phala_core
    )

    target_compile_options(_core
        PRIVATE
            $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
            $<$<CXX_COMPILER_ID:MSVC>:/W4 /Zc:__cplusplus>
    )

    install(TARGETS _core LIBRARY DESTINATION phala)
endif()
