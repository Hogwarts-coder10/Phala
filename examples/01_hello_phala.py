# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""Smoke test: confirm the C++ core compiled and is importable."""
import phala

print("Phala version :", phala.__version__)
print("C++ standard  :", phala.cpp_standard())

# Deterministic RNG from the C++ core
rng = phala.CppRng(123)
print("RNG ok:", type(rng).__name__)

# Peek at an environment
env = phala.GridWorld(rows=4, cols=4, seed=0)
state, info = env.reset()
print("Start state:", state, "-> coord", env.state_to_coord(state))
print("Obs space:", env.observation_space, "| Action space:", env.action_space)
