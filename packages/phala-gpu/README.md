# phala-gpu

Common GPU management, discovery, and diagnostics infrastructure for [Phala](https://github.com/Hogwarts-coder10/Phala).

> **Status:** Early-stage (`0.1.x`). Provides hardware discovery, backend resolution, and diagnostics. Full GPU RL training integration (`device="gpu"`) is not included in this phase; core `phala` remains CPU-first and FP64 by default.

## Installation

Install alongside core `phala` via the `gpu` extra:

```bash
pip install "phala[gpu]"
```

Or install directly:

```bash
pip install phala phala-gpu
```

To also install the Linux Vulkan backend plugin:

```bash
pip install phala-backend-vulkan
```

## What It Includes

- **Extended hardware discovery** and capability probing beyond the stdlib-only core probe.
- **Lazy backend registry** using Python entry points (`phala.gpu_backends`) so plugins are not eagerly imported during discovery.
- **Backend resolver & safe installer** backing `phala gpu setup` with explicit confirmation and `--dry-run` support.
- **Diagnostics & JSON schema v1** powering `phala gpu info` and `phala gpu doctor`.

## Usage

```bash
phala gpu detect
phala gpu detect --json
phala gpu info
phala gpu doctor
phala gpu setup --dry-run
```

## Platform & Driver Notes

- Pure Python package (no native binaries).
- Compatible system GPU drivers are a prerequisite and are never installed automatically.
- Planned backends (CUDA, HIP, SYCL) are reserved registry entries only and are not currently installable.

## License

Apache-2.0

