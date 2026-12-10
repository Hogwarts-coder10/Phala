# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""Solve a GridWorld exactly with Dynamic Programming, then inspect the Bellman breakdown."""
import numpy as np
from phala.dp import ValueIteration, PolicyIteration
from phala.env import GridWorld

ARROWS = {0: "^", 1: ">", 2: "v", 3: "<"}   # Up, Right, Down, Left

env = GridWorld(rows=4, cols=4, start=(0, 0), goal=(3, 3),
                pits=[(1, 3)], obstacles=[(1, 1)], seed=0)

vi = ValueIteration(theta=1e-10).solve(env.mdp)
pi = PolicyIteration(theta=1e-10).solve(env.mdp)
print("Value Iteration converged:", vi.converged, "in", vi.iterations, "sweeps")
print("VI and PI agree on V*:", np.allclose(vi.values, pi.values))

print("\nOptimal policy:")
for r in range(env.rows):
    print(" ".join(ARROWS[int(vi.policy[env.coord_to_state(r, c)])] for c in range(env.cols)))

print("\nState values:")
print(np.round(vi.values.reshape(env.rows, env.cols), 2))

# White-box explanation of the start state
exp = vi.explain(env.coord_to_state(0, 0))
print("\n", exp["summary"])
for a in exp["actions"]:
    print(f"  action {a['action']}: Q={a['q_value']:.3f}  advantage={a['advantage']:.3f}  optimal={a['is_optimal']}")
