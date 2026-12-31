# Phala GPU CLI & Backend Management System

**Status:** Proposed design · Draft 0.2 — 2026-12-30

**Scope:** GPU management infrastructure and Vulkan feasibility; no full GPU RL training in this phase. Supersedes Draft 0.1.

## 1. Objective

Provide hardware discovery, backend selection, installation and diagnostics without forcing CPU users to install GPU dependencies. Preserve the existing FP64 CPU engine and make GPU acceleration an optional extension. Phala owns its GPU runtime and native kernels; vendor libraries and compiler integrations remain optional.

## 2. User experience

```bash
pip install phala             # Existing CPU-only installation
phala gpu detect              # Works with CPU-only installation
pip install "phala[gpu]"      # Common GPU infrastructure
phala gpu setup
phala gpu doctor
```

Future execution API (proposed, not implemented):

```python
agent = PPO(..., device="gpu", dtype="float32")
```

GPU FP64 and mixed precision are optional future capabilities, subject to hardware support and numerical validation. Existing CPU behavior remains unchanged.

## 3. CLI command specification

| Command | CPU-only installation | GPU extra | Priority |
|---|---|---|---|
| `phala gpu detect` | Hardware discovery | Extended probes | P0 |
| `phala gpu info` | Basic inventory | Full inventory | P0 |
| `phala gpu list` | Package metadata | Full registry | P0 |
| `phala gpu doctor` | Basic checks | Full diagnostics | P0 |
| `phala gpu setup` | Installation hint | Resolve/install | P0 |
| `phala gpu test` | Installation hint | Kernel correctness | P1 |
| `phala gpu benchmark` | Installation hint | Performance | P2 |
| `phala gpu remove` | Installation hint | Explicit removal | P2 |

CPU-only commands use stdlib and existing system libraries only; no GPU package import at CLI startup. Unsupported platforms report unknown rather than inventing capabilities.

## 4. Architecture

```mermaid
flowchart TD
    CLI[Phala CLI] --> M[GPU Management Layer]
    API[Python API] --> M
    M --> D[Hardware Detector]
    M --> R[Backend Registry]
    M --> S[Backend Resolver]
    M --> I[Package Installer]
    M --> G[Phala GPU Runtime]
    G --> V[Vulkan]
    G --> C[CUDA]
    G --> H[HIP]
    G --> Y[SYCL]
```

Vulkan is the sole initial implementation candidate, subject to feasibility and correctness gates on Intel Arc. CUDA, HIP and SYCL are reserved registry entries, not installable products in this phase. Vulkan is cross-vendor. Triton is a potential external compiler integration, not a required runtime.

## 5. Command behavior

### `phala gpu detect`

Enumerate physical GPUs, inspect drivers, probe capabilities and recommend a backend. Detection must be read-only and must work even when no computational backend is installed.

Illustrative output (not a verified hardware probe):

```text
Phala — GPU Hardware Discovery
Device 0: Intel Arc Graphics
Vendor: Intel
Type: Integrated
Memory: Shared

Backend compatibility:
  Vulkan  Compatible
  SYCL    Planned (not shipped)
  CUDA    Planned (not shipped)
  HIP     Planned (not shipped)

Recommended backend: Vulkan
Install the GPU extra, then run 'phala gpu setup' to continue.
```

Support `--json` for detect and doctor. Both emit a single JSON document on stdout (diagnostics on stderr), with stable exit codes: 0 successful command, 1 failed required check/operation, 2 invalid usage. No GPU found is a successful detection, not an error. Example schema (illustrative):

```json
{
  "schema_version": 1,
  "phala_version": "0.5.0",
  "backend_abi_version": 1,
  "command": "detect",
  "devices": [],
  "backends": [],
  "checks": [],
  "recommendation": null
}
```

ABI version is null if the GPU runtime is absent. Use null/unknown for unverified fields, stable status enums, and reason codes. Doctor checks use pass/fail/warn/not_tested. Additive fields are permitted in schema 1; breaking changes require a new schema version. Publish fixtures and schema tests in M28–M34.

### `phala gpu setup`

Resolve a backend using hardware capabilities, driver availability, OS, architecture, Python version, compatible wheel availability and Phala version. Display the installation plan and request explicit approval.

```bash
phala gpu setup --backend vulkan
phala gpu setup --backend cuda  # Clear not-yet-supported error in this release
phala gpu setup --dry-run
```

Example installation plan:

```text
Detected GPU: Intel Arc Graphics
Backend: Vulkan
Install: phala-backend-vulkan (compatible version)
Proceed with installation? [y/N]
```

Install only into the current Python environment using `sys.executable -m pip`, with an argument list rather than a shell command. Respect externally managed environments; never bypass their protections or install system drivers. Use an allowlisted backend package registry and verify version compatibility. Re-probe in a fresh process after installation. Do not report readiness until initialization succeeds.

### `phala gpu info` and `phala gpu doctor`

Report installed packages, versions, devices, backend availability, driver status, supported dtypes and initialization status. Doctor should distinguish PASS, FAIL, WARN and NOT TESTED. Memory allocation and kernel execution checks must remain NOT TESTED until functional backend implementations exist.

## 6. Hardware discovery

| Backend | Discovery mechanism |
|---|---|
| Vulkan | `vkEnumeratePhysicalDevices()` and feature queries |
| CUDA | `cuInit()`, `cuDeviceGetCount()` |
| HIP | `hipGetDeviceCount()` |
| SYCL | Optional native probe |
| Linux fallback | PCI/sysfs |
| Windows fallback | DXGI enumeration |

Dynamically load available libraries where practical. Distinguish hardware presence, driver availability, installed backend, supported capabilities and actual execution readiness. Handle missing libraries, multiple GPUs, CPU-only systems and duplicate device enumeration across APIs. Never infer compute compatibility from vendor name alone.

### Device identity and deduplication

On Linux, normalize PCI BDF (`0000:00:02.0`) from sysfs, Vulkan `VK_EXT_pci_bus_info` when exposed, CUDA `cuDeviceGetPCIBusId` and HIP `hipDeviceGetPCIBusId` when available. SYCL identity depends on its underlying backend. On Windows use valid adapter LUIDs where available; use device UUIDs only when their semantics permit cross-API matching. PCI BDF is topology-local, not a permanent hardware serial number. Never merge by vendor/name alone; retain ambiguous records and their provenance. Preserve distinct logical devices/partitions even when they share a physical PCI device. Record per-backend device handles separately from physical identity.

## 7. Device information model

```cpp
enum class DeviceVendor { Intel, NVIDIA, AMD, Unknown };
enum class BackendType { Vulkan, CUDA, HIP, SYCL };
enum class Support { Unknown, Unsupported, Supported };

struct DeviceCapabilities {
    Support fp32, fp64, fp16, bf16;
};

struct DeviceIdentity {
    std::string runtime_id;
    std::optional<std::string> pci_bdf;
    std::optional<std::string> uuid;
    std::optional<std::string> luid;
};

struct DeviceInfo {
    DeviceIdentity identity;
    std::string name;
    DeviceVendor vendor;
    std::optional<bool> integrated;
    std::optional<bool> shared_memory;
    std::optional<uint64_t> memory_bytes;
    std::vector<BackendType> available_backends;
    std::map<BackendType, DeviceCapabilities> capabilities;
};
```

This is an interface sketch. Capabilities are backend-specific; unknown is not equivalent to unsupported. Shared memory is not necessarily a fixed dedicated VRAM capacity.

FP32 is the proposed GPU default, subject to correctness and matched multi-seed Double DQN validation. Query Vulkan `shaderFloat64` rather than assuming support on Meteor Lake; support does not imply good throughput. Reject unsupported explicit dtype requests; never silently downgrade. Mixed precision is deferred. CPU FP64 remains unchanged.

## 8. Packaging

Keep a monorepo initially, with independently distributed optional native components.

```toml
[project.scripts]
phala = "phala.cli:main"

[project.optional-dependencies]
gpu = ["phala-gpu"]
vulkan = ["phala-gpu", "phala-backend-vulkan"]
# CUDA/HIP/SYCL extras are deferred until packages exist.
```

Merge these entries with existing metadata, including the visualization extra. Package names and entry points are proposals; verify availability and define compatible version constraints before publishing. Extras cannot detect GPU hardware or dynamically choose a wheel based on GPU vendor. `phala[gpu]` installs common infrastructure only; setup installs the selected backend. Compatible system drivers remain a prerequisite.

### Plugin contract (M28)

Use Python entry points for installed plugin discovery:

```toml
[project.entry-points."phala.gpu_backends"]
vulkan = "phala_backend_vulkan:register"
```

Enumerate metadata with `importlib.metadata.entry_points(group="phala.gpu_backends")` without calling `load()` on every entry. Load only a selected trusted plugin or explicitly requested probe, preferably in an isolated subprocess. Entry-point discovery does not prove compatibility. The factory returns a descriptor containing backend ID, package version, supported Phala/runtime version ranges, ABI version and callable probe/initialize hooks. Check distribution requirements before loading and validate the descriptor before initialization. Reject duplicate backend IDs deterministically. Planned registry entries cannot be installed. Installer uses only official allowlisted package names, compatible versions and available wheels; do not execute arbitrary entry-point-supplied installation commands.

### Native ABI contract

Separate package/API compatibility, native ABI compatibility and JSON schema compatibility. For independently compiled native plugins, propose a versioned C-compatible interface with opaque handles, fixed-width types, explicit status codes, ownership/release functions and a size/version-tagged function table. No C++ STL objects or exceptions cross the ABI boundary. Negotiate ABI before calling runtime functions; reject incompatible versions. M28 must specify allocator ownership, lifetimes, synchronization and error propagation. Python entry points are discovery, not the native ABI itself. Exact signatures remain to be designed.

Initial release matrix: core + common GPU package + Vulkan only, with Linux/Intel Arc as first validated target. Windows and other hardware are not advertised as supported until tested. Pin compatible package versions in release metadata and preserve the existing viz extra.

## 9. Proposed repository structure

```text
Phala/
├── python/
│   └── phala/
│       ├── cli/
│       │   ├── __init__.py
│       │   ├── main.py
│       │   └── gpu.py
│       └── _gpu_discovery.py  # stdlib-only core probe
├── packages/
│   ├── phala-gpu/
│   │   ├── pyproject.toml
│   │   └── phala_gpu/
│   │       ├── discovery.py  # extends core probe
│   │       ├── registry.py
│   │       ├── resolver.py
│   │       ├── installer.py
│   │       └── diagnostics.py
│   └── backends/
│       └── vulkan/  # only initial backend
├── cpp/
│   ├── include/phala/runtime/
│   │   ├── device.hpp
│   │   ├── capabilities.hpp
│   │   ├── backend.hpp
│   │   └── discovery.hpp
│   └── src/
│       ├── runtime/
│       └── backends/
└── docs/architecture/gpu/
    ├── architecture.svg
    ├── cli-design.md
    └── packaging.md
```

Python root corrected to `python/phala/` per repository review; remaining new paths are proposals. Keep the existing CPU sources and build targets unchanged.

## 10. CLI implementation dependencies

Use the Python standard library for the CLI itself; no additional CLI framework is required.

| Module | Purpose |
|---|---|
| `argparse` | CLI |
| `importlib.metadata` | Plugin discovery |
| `ctypes` | Native probes |
| `subprocess` | Installation and isolated probes |
| `json` | Machine-readable output |
| `pathlib` | Paths |
| `platform`, `sys` | System information |

Expose shared discovery logic to the Python API, rather than duplicating it in the CLI. Native GPU probes may require separately packaged code or existing driver libraries.

## 11. Development roadmap

-   [ ] **M28 --- GPU architecture specification:** Define package boundaries, device identity, entry-point contract, native ABI and JSON schema.
-   [ ] **M29 --- CLI foundation:** Implement `phala` and GPU subcommands with argparse; enable CPU-only detect/info/list/basic doctor; handle missing GPU extra gracefully.
-   [ ] **M30 --- Hardware discovery:** Implement device enumeration, deduplication and driver/capability probing. Start with Linux and the locally available Intel Arc GPU; other platforms require validation.
-   [ ] **M31 --- Backend registry and resolver:** Discover installed plugins and recommend compatible backends with explicit reasons.
-   [ ] **M32 --- Backend installation:** Implement setup, dry-run, version checks and explicit approval.
-   [ ] **M33 --- Diagnostics:** Implement info, doctor and versioned JSON output; prototype Vulkan initialization and minimal FP32 compute as a feasibility gate.
-   [ ] **M34 --- Packaging and validation:** Test optional wheels, CPU isolation, ABI/schema compatibility and installation workflows. Publish Vulkan only if feasibility gates pass.

Milestone numbering is provisional. Actual computational kernels and full RL GPU integration follow this infrastructure phase.

## 12. Non-negotiable requirements

-   Preserve the existing CPU engine and FP64 behavior.
-   No mandatory GPU dependencies or heavyweight ML frameworks.
-   No automatic system driver installation or silent package installation.
-   No silent CPU fallback or precision downgrade.
-   No installation into an unrelated Python environment.
-   Load only necessary vendor runtimes.
-   Enforce backend/core version compatibility.
-   Distinguish hardware presence, runtime availability and execution capability.
-   Support explicit backend overrides and reproducible configuration reporting.

## 13. Validation and definition of done

Test CPU-only installations, missing drivers, unavailable wheels, multiple GPUs, incompatible backend versions, canceled setup, dry-run, JSON output and successful initialization. Verify existing CPU tests and benchmarks remain unaffected. Measure installation footprint and dependency count.

Additional acceptance tests: CPU-only wheel has no GPU dependency; CLI does not eagerly load plugins; duplicate BDF observations merge only with sufficient evidence; logical partitions remain distinct; missing identifiers remain unknown; unsupported FP64 requests fail explicitly; planned backends cannot install; ABI mismatch and duplicate entry points fail safely; JSON fixtures validate schema 1; dry-run/cancel leave environment unchanged. Check installed size and dependency counts for core, GPU extra and Vulkan backend separately. Validate Vulkan allocation and a minimal FP32 compute operation against a CPU reference before claiming execution readiness; full RL training is out of scope.

The infrastructure phase is complete when discovery and diagnostics work without a computational backend, and the installer can safely resolve and install a compatible published backend package when available. Full end-to-end GPU readiness requires a functional backend and successful allocation/kernel tests; do not claim this before those exist.

```bash
pip install "phala[gpu]"
phala gpu detect
phala gpu setup
phala gpu doctor
```

**Design principle:** Users should pay the computational and dependency costs only for the capabilities they actually use.


## 14. Draft 0.2 change log and open decisions

- Corrected Python source root; moved lightweight discovery into the CPU package.
- Reduced initial distribution matrix to Vulkan; reserved other backend IDs.
- Added cross-API identity, lazy entry-point discovery, native ABI versioning and JSON schema 1.
- Preserved explicit installation approval, CPU FP64 and optional GPU dependencies.
- Open: exact native ABI signatures, package version constraints, wheel platform matrix, Vulkan performance and actual Intel Arc FP64 capability. These require implementation and hardware validation; no benchmark or compatibility result is claimed by this specification.
