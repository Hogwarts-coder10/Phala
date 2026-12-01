# Contributing to Phala

Thank you for your interest in contributing to **Phala**! We welcome bug reports, mathematical validations, documentation improvements, benchmarks, and feature implementations aligned with our roadmap.

## Core Principles

Before opening a pull request, please ensure your contribution respects Phala's architectural boundaries (see [ARCHITECTURE.md](ARCHITECTURE.md)):

1. **Classical RL First:** Stage 1 focuses strictly on Classical Reinforcement Learning. Deep RL features are deferred until the Classical RL foundation is mature.
2. **Python Reference First:** All RL algorithms must first be implemented in Python using NumPy for readability and mathematical transparency.
3. **C++20 Core Independence:** `phala_core` must compile cleanly without Python, NumPy, or `nanobind` dependencies.
4. **Measured Acceleration:** C++ optimizations are introduced only after profiling and benchmarking demonstrate a clear bottleneck in the Python baseline.
5. **Minimal Dependencies:** Avoid introducing external libraries without explicit architectural justification and GPL-3.0-or-later license compatibility.

## Local Development Setup

### 1. Standalone C++20 Core & GoogleTest

```bash
cmake -S . -B build-cpp -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DPHALA_BUILD_PYTHON=OFF -DPHALA_BUILD_TESTS=ON
cmake --build build-cpp
ctest --test-dir build-cpp --output-on-failure
```

### 2. Python Package & `pytest`

Bash

```
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
pytest
```

## Coding Standards

- **C++:** C++20 (`-std=c++20`), RAII, `const` correctness, clear ownership semantics, standard C++ exceptions, and zero compiler warnings under `-Wall -Wextra -Wpedantic`.
    
- **Python:** Type annotations on all public APIs, clear docstrings, NumPy-based numerical operations, and `pytest` unit/reproducibility coverage.
    
- **Testing:** Every new feature or bug fix must include unit tests. Mathematical algorithms must include analytical or reference validation tests, and stochastic routines must verify deterministic seeding.


By contributing to Phala, you agree that your contributions will be licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**. Include the standard SPDX header at the top of new source files:

```
SPDX-License-Identifier: GPL-3.0-or-later
```

