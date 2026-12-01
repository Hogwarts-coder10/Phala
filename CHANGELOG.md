# Changelog

All notable changes to **Phala** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **M0 — Project Infrastructure:**
  - Initial repository structure, `GPL-3.0-or-later` `LICENSE`, `README.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `CONTRIBUTING.md`, and `CHANGELOG.md`.
  - Standalone C++20 static library (`phala_core`) with zero Python, NumPy, or `nanobind` dependencies.
  - `nanobind` integration module (`phala._core`) and `scikit-build-core` packaging (`pyproject.toml`).
  - GoogleTest (`cpp/tests/test_core.cpp`) and `pytest` (`tests/python/test_import.py`) test suites.
  - GitHub Actions CI workflow verifying independent C++ and Python builds.