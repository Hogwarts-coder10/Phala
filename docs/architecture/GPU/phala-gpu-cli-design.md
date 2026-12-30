# Phala GPU CLI & Backend Management System

**Status:** Proposed design · Draft 0.1

## 1. Objective

Provide hardware discovery, backend selection, installation and diagnostics without forcing CPU users to install GPU dependencies. Preserve the existing FP64 CPU engine and make GPU acceleration an optional extension. Phala owns its GPU runtime and native kernels; vendor libraries and compiler integrations remain optional.

## 2. User experience

``` bash
pip install phala             # Existing CPU-only installation
pip install "phala[gpu]"      # Common GPU infrastructure
phala gpu detect
phala gpu setup
phala gpu doctor
```

Future execution API (proposed, not implemented):

``` python
agent = PPO(..., device="gpu", dtype="float32")
```

GPU FP64 and mixed precision are optional future capabilities, subject to hardware support and numerical validation. Existing CPU behavior remains unchanged.

## 3. CLI command specification

  ---------------------------------------------------------------------------------------------
  Command                 Responsibility                                Priority
  ----------------------- --------------------------------------------- -----------------------
  `phala gpu detect`      Discover hardware, drivers and capabilities   P0

  `phala gpu setup`       Resolve and install a compatible backend      P0

  `phala gpu info`        Report device and runtime information         P0

  `phala gpu doctor`      Diagnose compatibility and configuration      P0

  `phala gpu list`        List installed and supported backends         P1

  `phala gpu test`        Validate GPU execution correctness            P1

  `phala gpu benchmark`   Benchmark GPU operations                      P2

  `phala gpu remove`      Uninstall an optional backend                 P2
  ---------------------------------------------------------------------------------------------

## 4. Architecture

``` mermaid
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

Backend choices are candidates, not commitments. Vulkan is cross-vendor. Triton is a potential external compiler integration, not a required runtime.

## 5. Command behavior

### `phala gpu detect`

Enumerate physical GPUs, inspect drivers, probe capabilities and recommend a backend. Detection must be read-only and must work even when no computational backend is installed.

Illustrative output (not a verified hardware probe):

``` text
Phala — GPU Hardware Discovery
Device 0: Intel Arc Graphics
Vendor: Intel
Type: Integrated
Memory: Shared

Backend compatibility:
  Vulkan  Compatible
  SYCL    Runtime missing
  CUDA    Incompatible
  HIP     Incompatible

Recommended backend: Vulkan
Run 'phala gpu setup' to continue.
```

Support `phala gpu detect --json` with a documented, versioned schema for automation and research reproducibility.

### `phala gpu setup`

Resolve a backend using hardware capabilities, driver availability, OS, architecture, Python version, compatible wheel availability and Phala version. Display the installation plan and request explicit approval.

``` bash
phala gpu setup --backend vulkan
phala gpu setup --backend cuda
phala gpu setup --dry-run
```

Example installation plan:

``` text
Detected GPU: Intel Arc Graphics
Backend: Vulkan
Install: phala-backend-vulkan (compatible version)
Proceed with installation? [y/N]
```

Install only into the current Python environment using `sys.executable -m pip`, with an argument list rather than a shell command. Respect externally managed environments; never bypass their protections or install system drivers. Use an allowlisted backend package registry and verify version compatibility. Re-probe in a fresh process after installation. Do not report readiness until initialization succeeds.

### `phala gpu info` and `phala gpu doctor`

Report installed packages, versions, devices, backend availability, driver status, supported dtypes and initialization status. Doctor should distinguish PASS, FAIL, WARN and NOT TESTED. Memory allocation and kernel execution checks must remain NOT TESTED until functional backend implementations exist.

## 6. Hardware discovery

  Backend            Discovery mechanism
  ------------------ ------------------------------------------------------------
  Vulkan             `vkEnumeratePhysicalDevices()` and feature queries
  CUDA               `cuInit()`, `cuDeviceGetCount()`
  HIP                `hipGetDeviceCount()`
  SYCL               `sycl::device::get_devices()` via an optional native probe
  Linux fallback     PCI/sysfs information
  Windows fallback   DXGI adapter enumeration

Dynamically load available libraries where practical. Distinguish hardware presence, driver availability, installed backend, supported capabilities and actual execution readiness. Handle missing libraries, multiple GPUs, CPU-only systems and duplicate device enumeration across APIs. Never infer compute compatibility from vendor name alone.

## 7. Device information model

``` cpp
enum class DeviceVendor { Intel, NVIDIA, AMD, Unknown };
enum class BackendType { Vulkan, CUDA, HIP, SYCL };
enum class Support { Unknown, Unsupported, Supported };

struct DeviceCapabilities {
    Support fp32, fp64, fp16, bf16;
};

struct DeviceInfo {
    std::string id;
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

## 8. Packaging

Keep a monorepo initially, with independently distributed optional native components.

``` toml
[project.scripts]
phala = "phala.cli:main"

[project.optional-dependencies]
gpu = ["phala-gpu"]
vulkan = ["phala-gpu", "phala-backend-vulkan"]
cuda = ["phala-gpu", "phala-backend-cuda"]
hip = ["phala-gpu", "phala-backend-hip"]
sycl = ["phala-gpu", "phala-backend-sycl"]
```

Merge these entries with existing metadata, including the visualization extra. Package names and entry points are proposals; verify availability and define compatible version constraints before publishing. Extras cannot detect GPU hardware or dynamically choose a wheel based on GPU vendor. `phala[gpu]` installs common infrastructure only; setup installs the selected backend. Compatible system drivers remain a prerequisite.

## 9. Proposed repository structure

``` text
Phala/
├── phala/
│   └── cli/
│       ├── __init__.py
│       ├── main.py
│       └── gpu.py
├── packages/
│   ├── phala-gpu/
│   │   ├── pyproject.toml
│   │   └── phala_gpu/
│   │       ├── discovery.py
│   │       ├── registry.py
│   │       ├── resolver.py
│   │       ├── installer.py
│   │       └── diagnostics.py
│   └── backends/
│       ├── vulkan/
│       ├── cuda/
│       ├── hip/
│       └── sycl/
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

Adapt paths to the actual repository layout before implementation.

## 10. CLI implementation dependencies

Use the Python standard library for the CLI itself; no additional CLI framework is required.

  Module                 Purpose
  ---------------------- ----------------------------------------------
  `argparse`             Commands and arguments
  `importlib.metadata`   Installed backend discovery and entry points
  `ctypes`               Lightweight native probes where appropriate
  `subprocess`           Explicit installation and isolated probes
  `json`                 Machine-readable output
  `pathlib`              Configuration paths
  `platform`, `sys`      System and interpreter information

Expose shared discovery logic to the Python API, rather than duplicating it in the CLI. Native GPU probes may require separately packaged code or existing driver libraries.

## 11. Development roadmap

-   [ ] **M28 --- GPU architecture specification:** Define package boundaries, device models and backend contracts.
-   [ ] **M29 --- CLI foundation:** Implement `phala` and GPU subcommands with argparse; handle missing GPU extra gracefully.
-   [ ] **M30 --- Hardware discovery:** Implement device enumeration and driver/capability probing. Start with Linux and the locally available Intel Arc GPU; other platforms require validation.
-   [ ] **M31 --- Backend registry and resolver:** Discover installed plugins and recommend compatible backends with explicit reasons.
-   [ ] **M32 --- Backend installation:** Implement setup, dry-run, version checks and explicit approval.
-   [ ] **M33 --- Diagnostics:** Implement info, doctor and versioned JSON output.
-   [ ] **M34 --- Packaging and validation:** Test optional wheels, CPU isolation and installation workflows.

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

The infrastructure phase is complete when discovery and diagnostics work without a computational backend, and the installer can safely resolve and install a compatible published backend package when available. Full end-to-end GPU readiness requires a functional backend and successful allocation/kernel tests; do not claim this before those exist.

``` bash
pip install "phala[gpu]"
phala gpu detect
phala gpu setup
phala gpu doctor
```

**Design principle:** Users should pay the computational and dependency costs only for the capabilities they actually use.
