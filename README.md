# Phala (फल)

**Phala** is a from-scratch Reinforcement Learning (RL) library combining readable Python algorithms with a C++20 computational core.

> *Build openly. Understand deeply. Embed anywhere.*

## Architectural Boundaries

- **`phala_core` (C++20):** Independent static library with zero Python, NumPy, or `nanobind` dependencies.
- **`phala._core` (`nanobind`):** Thin integration layer translating types, buffers, and exceptions between Python and C++.
- **`phala` (Python + NumPy):** Primary public API, environments, policies, agents, and reference RL algorithms.

## Building & Testing

### Standalone C++ Core (No Python)

```bash
cmake -S . -B build-cpp -DPHALA_BUILD_PYTHON=OFF -DPHALA_BUILD_TESTS=ON
cmake --build build-cpp
ctest --test-dir build-cpp --output-on-failure
```
### Python Package & Test Suite
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
pytest
```

## License

This project is licensed under [Apache-2.0 License](LICENSE)
