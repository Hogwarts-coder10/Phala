# Phala GPU Packaging & Compatibility Contract (M28)

**Status:** Draft 0.2 / M28 Specification\
**Core invariant:** `pip install phala` remains CPU-only, FP64-default, with zero GPU dependencies.

## Package Matrix (Initial Release)

| Package | Role | Extra | Mandatory GPU Deps | Shipped in Initial Phase |
| --- | --- | --- | --- | --- |
| `phala` | Core FP64 CPU engine, stdlib CLI, lightweight `_gpu_discovery.py` | *(default)* | None | Yes |
| `phala-gpu` | Common GPU management layer (registry, resolver, installer, diagnostics) | `phala[gpu]` | None (stdlib + core) | Yes |
| `phala-backend-vulkan` | Native Vulkan runtime & FP32 compute kernels | `phala[vulkan]` | System Vulkan loader/driver | Feasibility-gated (Linux / Intel Arc) |
| `phala-backend-cuda` | Reserved registry entry | *(deferred)* | — | No |
| `phala-backend-hip` | Reserved registry entry | *(deferred)* | — | No |
| `phala-backend-sycl` | Reserved registry entry | *(deferred)* | — | No |

Existing extras (including `viz`) remain unchanged and must be merged, never replaced.

## Three Independent Compatibility Axes

1. **Package / Python API version:** SemVer (`phala`, `phala-gpu`, `phala-backend-*`). Core and optional packages declare explicit compatible ranges (e.g., `phala>=0.5.0,<0.6.0` for initial minor compatibility; final pins locked in M34).
2. **Native C ABI version:** `PHALA_BACKEND_ABI_VERSION` (uint32, starts at `1`). Checked before invoking any backend function table entry.
3. **CLI JSON schema version:** `schema_version` (int, starts at `1`). Additive optional fields are allowed within `schema_version: 1`; breaking changes increment the version.

## Entry-Point Plugin Contract

Group: `phala.gpu_backends`

```toml
[project.entry-points."phala.gpu_backends"]
vulkan = "phala_backend_vulkan:register"
```

### Discovery Rules

* Enumerate with `importlib.metadata.entry_points(group="phala.gpu_backends")`.
* **Never** call `ep.load()` eagerly on CLI startup or across all installed plugins.
* Load only a user-selected/explicitly probed plugin, preferably inside an isolated subprocess.
* Validate distribution version constraints *before* calling `register()`.
* Duplicate `backend_id` entries fail deterministically with `status = "error"` and `reason_code = "DUPLICATE_BACKEND_ID"`.

### `register()` Return Descriptor

`register()` takes no arguments and returns a plain `dict` (no heavyweight imports required to build it):

```python
{
    "backend_id": "vulkan",          # str, lowercase allowlisted ID
    "package_name": "phala-backend-vulkan",
    "package_version": "0.1.0",      # str (SemVer)
    "phala_version_range": ">=0.5.0,<0.6.0",
    "runtime_version_range": ">=0.1.0,<0.2.0",
    "abi_version": 1,                # int, matches PHALA_BACKEND_ABI_VERSION
    "probe": ...,                    # callable returning structured probe dict
    "initialize": ...,               # callable returning backend handle/status
}
```

### Installer Allowlist Rules

* Only packages explicitly listed in the trusted registry (`phala-backend-vulkan` in this phase) may be installed.
* Planned/reserved IDs (`cuda`, `hip`, `sycl`) cannot be installed and return exit code `1` with `reason_code = "BACKEND_PLANNED_NOT_SHIPPED"`.
* Never execute install commands supplied by an entry point.
* Always invoke `sys.executable -m pip install ...` as an argument list (no shell), requiring explicit user approval and respecting PEP 668 externally managed environments.