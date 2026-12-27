# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""EASY: See how four exploration policies treat the same Q-values."""
import numpy as np
from phala.policies import EpsilonGreedyPolicy, GreedyPolicy, RandomPolicy, SoftmaxPolicy

q = np.array([0.4, 1.8, 1.8, -0.5])   # actions 1 and 2 are tied for best

policies = {
    "random": RandomPolicy(4, seed=0),
    "greedy": GreedyPolicy(4, seed=0),
    "epsilon-greedy": EpsilonGreedyPolicy(4, seed=0),
    "softmax": SoftmaxPolicy(4, seed=0),
}

print("Q-values:", q)
for name, pol in policies.items():
    picks = [pol.select_action(q) for _ in range(10_000)]
    freq = np.bincount(picks, minlength=4) / len(picks)
    print(f"\n{name}")
    print("  probabilities:", np.round(pol.action_probs(q), 3))
    print("  sampled freq :", np.round(freq, 3))

# Try: change q, or make one action far better, and watch softmax react.
