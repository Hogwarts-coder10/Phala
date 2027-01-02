# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""Micro-benchmarks for `phala.nn` ops, autograd overhead, and Python/C++ transfers."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable

import numpy as np

import phala
from phala import _core, nn


def _env_metadata() -> dict[str, Any]:
    return {
        "phala_version": str(phala.__version__),
        "phala_core_version": str(phala.core_version()),
        "cpp_standard": str(_core.cpp_standard()),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(),
    }


def _time_op(fn: Callable[[], Any], warmup: int = 20, iters: int = 200) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def _check_memory_growth(iters: int = 1000) -> dict[str, float]:
    """Verify forward+backward loops don't leak Python-side or graph memory."""
    mlp = nn.MLP([4, 32, 2], hidden_activation=nn.Activation.Tanh, seed=42)
    x_np = np.random.default_rng(0).standard_normal((64, 4)).astype(np.float64)
    y_np = np.zeros((64, 2), dtype=np.float64)

    tracemalloc.start()
    snap_start = tracemalloc.take_snapshot()
    for _ in range(iters):
        out = mlp.forward(nn.Tensor.from_numpy(x_np))
        loss = nn.mse_loss(out, nn.Tensor.from_numpy(y_np))
        loss.backward()
    snap_end = tracemalloc.take_snapshot()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    diff_bytes = sum(s.size_diff for s in snap_end.compare_to(snap_start, "lineno"))
    return {
        "iters": iters,
        "python_net_growth_kb": diff_bytes / 1024.0,
        "python_current_kb": current / 1024.0,
        "python_peak_kb": peak / 1024.0,
    }


def main() -> None:
    default_out = f"benchmarks/results/nn_ops_v{phala.__version__}.json"
    parser = argparse.ArgumentParser(description=f"Run Phala v{phala.__version__} nn op micro-benchmarks.")
    parser.add_argument("--out", type=str, default=default_out, help="Path to save JSON benchmark results.")
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    results: dict[str, Any] = {
        "metadata": _env_metadata(),
        "transfer_ops": {},
        "nn_ops": {},
        "memory": {},
    }

    # 1. Python <-> C++ transfer overhead
    for batch in (1, 32, 64, 256):
        arr = np.ascontiguousarray(rng.standard_normal((batch, 4)), dtype=np.float64)
        t_obj = nn.Tensor.from_numpy(arr)
        results["transfer_ops"][f"from_numpy_{batch}x4"] = _time_op(
            lambda a=arr: nn.Tensor.from_numpy(a), warmup=50, iters=500
        )
        results["transfer_ops"][f"to_numpy_{batch}x4"] = _time_op(
            lambda t=t_obj: t.numpy(), warmup=50, iters=500
        )

    # 2. MLP forward + backward across typical RL batch sizes
    for hidden in ((32,), (64, 64)):
        label = "x".join(map(str, hidden))
        mlp = nn.MLP([4, *hidden, 2], hidden_activation=nn.Activation.Tanh, seed=42)
        for batch in (1, 32, 64, 256):
            x_np = np.ascontiguousarray(rng.standard_normal((batch, 4)), dtype=np.float64)
            target_np = np.zeros((batch, 2), dtype=np.float64)
            actions = [int(i % 2) for i in range(batch)]
            adv_np = np.ones((batch,), dtype=np.float64)

            def _fwd(x: np.ndarray = x_np, m: nn.MLP = mlp) -> Any:
                return m.forward(nn.Tensor.from_numpy(x))

            def _fwd_bwd(
                x: np.ndarray = x_np,
                t: np.ndarray = target_np,
                m: nn.MLP = mlp,
            ) -> Any:
                out = m.forward(nn.Tensor.from_numpy(x))
                loss = nn.mse_loss(out, nn.Tensor.from_numpy(t))
                loss.backward()

            def _pg_bwd(
                x: np.ndarray = x_np,
                acts: list[int] = actions,
                adv: np.ndarray = adv_np,
                m: nn.MLP = mlp,
            ) -> Any:
                logits = m.forward(nn.Tensor.from_numpy(x))
                lp = nn.log_softmax(logits)
                chosen = nn.gather(lp, acts)
                loss = nn.mean(nn.mul(chosen, nn.Tensor.from_numpy(adv)))
                loss.backward()

            key = f"mlp_{label}_bs{batch}"
            results["nn_ops"][f"{key}_fwd"] = _time_op(_fwd)
            results["nn_ops"][f"{key}_mse_fwd_bwd"] = _time_op(_fwd_bwd)
            results["nn_ops"][f"{key}_pg_fwd_bwd"] = _time_op(_pg_bwd)

    # 3. Memory leak smoke check
    results["memory"] = _check_memory_growth(iters=1000)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"=== phala v{phala.__version__} nn Micro-Benchmarks ===")
    for name, stats in results["transfer_ops"].items():
        print(f"  {name:24s}  {stats['mean_ms']:.4f} ± {stats['std_ms']:.4f} ms")
    print()
    for name, stats in results["nn_ops"].items():
        print(f"  {name:28s}  {stats['mean_ms']:.4f} ± {stats['std_ms']:.4f} ms")
    print("\n=== Memory Check (1000 fwd+bwd iters) ===")
    mem = results["memory"]
    print(
        f"  net growth: {mem['python_net_growth_kb']:.2f} KB | "
        f"peak: {mem['python_peak_kb']:.2f} KB"
    )
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()

