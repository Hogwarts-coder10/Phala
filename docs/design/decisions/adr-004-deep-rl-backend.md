# ADR-004: Deep RL Backend Strategy — From-Scratch C++20 Tensor & Autograd Core (`libphala_nn`)

- **Status:** Accepted
- **Date:** 2026-12-20
- **Scope:** Stage II — Deep Reinforcement Learning (`v0.3.0+`, M21–M27)

## Context
Stage II requires dense neural network function approximation, gradient-based optimization, and experience replay for DQN, Double/Dueling DQN, REINFORCE, and Actor-Critic methods (A2C/PPO). Pulling in PyTorch or JAX introduces multi-gigabyte dependencies and obscures the underlying forward/backward math, whereas pure-Python/NumPy autograd introduces unnecessary overhead on batched updates.

## Decision
1. **Lean C++20 Neural Core (`phala::nn`):** Build a minimal, standalone C++20 tensor and reverse-mode autograd module inside `libphala_core` with zero external deep learning dependencies.
2. **Intentionally Scoped Surface:** Restrict `v0.3.0` tensors strictly to contiguous 1D/2D `double` (or configurable scalar) row-major arrays—no N-D broadcasting engine, convolutions, or CUDA/GPU kernels until a concrete workload demands them.
3. **Core Primitives (M22):**
   - `Tensor` value/handle wrapping contiguous `std::vector<Scalar>` storage + gradient buffer + backward closure (`std::function<void()>`).
   - Layers & ops: `Linear` (dense matmul + bias), `ReLU`, `Tanh`, `MSELoss`, `HuberLoss`, `LogSoftmax` / `CrossEntropy`.
   - Optimizers: `SGD` and `Adam` with optional gradient norm clipping.
   - Weight sync helper (`copy_params_from`) for DQN target-network hard/soft (Polyak $\tau$) updates.
4. **`nanobind` Boundary & Checkpointing:** Expose forward/backward training steps as batch C++20 calls, expose parameter/gradient buffers as zero-copy NumPy views (consistent with ADR-001), and serialize weights into the existing `.npz` + `manifest.json` checkpoint format.
5. **Verification:** Every primitive and layer must pass central finite-difference numerical gradient checks ($|\hat{g} - g| < 10^{-6}$) in GoogleTest and `pytest`, plus AddressSanitizer/UBSan verification.

## Consequences
- **Positive:** 100% dependency-free, transparent, fast on CPU for classic-control Deep RL (`CartPole`, `MountainCar`, `Acrobot`), and fully consistent with Phala's first-principles architecture.
- **Trade-off:** Higher upfront C++20 implementation effort than wrapping PyTorch; complex architectures (CNNs, RNNs, multi-GPU) remain explicitly out of scope for `v0.3.0`.

