# Changelog

All notable changes to **Phala** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **M0 — Project Infrastructure:**
  - Initial repository structure, `Apache-2.0` `LICENSE`, `README.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `CONTRIBUTING.md`, and `CHANGELOG.md`.
  - Standalone C++20 static library (`phala_core`) with zero Python, NumPy, or `nanobind` dependencies.
  - `nanobind` integration module (`phala._core`) and `scikit-build-core` packaging (`pyproject.toml`).
  - GoogleTest (`cpp/tests/test_core.cpp`) and `pytest` (`tests/python/test_import.py`) test suites.
  - GitHub Actions CI workflow verifying independent C++ and Python builds.

### Added
- **M1 — Core Types and Computational Foundations:**
  - Added C++20 fixed-width primitive aliases (`u8`–`u64`, `i32`, `i64`, `f32`, `f64`, `usize`) and RL domain types (`Scalar`, `StateId`, `ActionId`, `Seed`, `StepFlags`, `DiscreteTransition`) in `phala/core/types.hpp`.
  - Added C++20 input and probability validation helpers in `phala/core/validation.hpp`.
  - Implemented deterministic C++20 `Rng` with `spawn()` stream splitting in `phala/random/rng.hpp` and `cpp/src/random/rng.cpp`.
  - Exposed `StepFlags`, `DiscreteTransition`, and `CppRng` to `phala._core` via `nanobind`.
  - Added Python core types (`StepResult`, `Transition`), validators (`validate_seed`, `validate_finite`, `validate_probability`, `validate_discount_factor`, `validate_probability_distribution`, `validate_shape`), and `SeedManager` independent RNG stream orchestration in `phala.core`.
  - Added GoogleTest (`test_m1_core.cpp`) and `pytest` (`test_m1_core.py`) unit test suites.
