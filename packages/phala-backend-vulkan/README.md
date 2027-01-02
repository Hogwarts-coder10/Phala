# phala-backend-vulkan

Vulkan compute backend plugin for [Phala](https://github.com/Hogwarts-coder10/Phala) (`phala-gpu`).

> **Status:** Experimental (`0.1.x`). Ships the compiled Vulkan backend shared library and SPIR-V shaders as an optional plugin for `phala-gpu`. Full GPU RL training is not yet integrated.

## Installation

```bash
pip install phala phala-gpu phala-backend-vulkan
```

## Platform Support

- **Linux `x86_64` (`manylinux_2_34_x86_64`)** only at this time.
- Windows and macOS wheels are not currently published.
- Requires a compatible system Vulkan loader and GPU driver (e.g., Mesa/Intel, NVIDIA, or AMD). The wheel does **not** hard-link against `libvulkan`.

## Verify Your Setup

```bash
phala gpu doctor
phala gpu detect --json
```

## Plugin Entry Point

Registered under the `phala.gpu_backends` entry-point group:

```toml
[project.entry-points."phala.gpu_backends"]
vulkan = "phala_backend_vulkan:register"
```

## License

Apache-2.0

