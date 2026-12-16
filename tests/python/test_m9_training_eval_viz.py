# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from phala.agents import EpsilonSchedule, PrioritizedSweeping, QLearning, SARSALambda
from phala.env import GridWorld
from phala.evaluation import EvalConfig, evaluate_policy
from phala.training import (
    CheckpointCallback,
    EarlyStoppingCallback,
    EvalCallback,
    ExperimentTracker,
    Trainer,
    TrainerConfig,
    load_checkpoint,
    save_checkpoint,
)
from phala.visualization import (
    format_policy_grid,
    format_value_grid,
    plot_gridworld_policy,
    plot_learning_curves,
    plot_value_heatmap,
)


def _make_gridworld(seed: int = 42) -> GridWorld:
    return GridWorld(
        rows=4,
        cols=4,
        start=(0, 0),
        goal=(3, 3),
        obstacles=[(1, 1)],
        step_reward=-0.04,
        slip_prob=0.0,
        max_steps=100,
        seed=seed,
    )


def test_evaluate_policy_multi_seed_deterministic() -> None:
    env = _make_gridworld(seed=42)
    sched = EpsilonSchedule(initial_epsilon=1.0, min_epsilon=0.05, decay_rate=0.98)
    agent = SARSALambda(16, 4, 0.2, 0.99, 0.8, schedule=sched, seed=7)
    agent.fit(env, episodes=250, max_steps_per_episode=100)

    metrics = evaluate_policy(
        agent,
        lambda: _make_gridworld(seed=10),
        EvalConfig(episodes=5, max_steps=50, deterministic=True, seeds=[10, 20], success_threshold=0.7),
    )
    assert metrics.mean_return > 0.7
    assert metrics.success_rate == pytest.approx(1.0)
    assert set(metrics.per_seed_mean_returns.keys()) == {10, 20}


def test_trainer_with_eval_early_stopping_and_checkpoint(tmp_path: Path) -> None:
    env = _make_gridworld(seed=5)
    sched = EpsilonSchedule(initial_epsilon=0.2, min_epsilon=0.05, decay_rate=0.98)
    agent = PrioritizedSweeping(
        16, 4, planning_steps=15, priority_threshold=1e-4, learning_rate=0.3, discount_factor=0.99, schedule=sched, seed=21
    )

    eval_cb = EvalCallback(
        eval_env=lambda: _make_gridworld(seed=99),
        eval_every=10,
        eval_config=EvalConfig(episodes=5, max_steps=50, deterministic=True),
        restore_best=True,
    )
    early_cb = EarlyStoppingCallback(target_return=0.72, window=10, min_episodes=15)
    ckpt_cb = CheckpointCallback(save_dir=tmp_path / "ckpts", save_every=10)

    trainer = Trainer(
        config=TrainerConfig(total_episodes=200, max_steps_per_episode=100, chunk_size=10),
        callbacks=[eval_cb, early_cb, ckpt_cb],
    )
    result = trainer.train(agent, env)

    assert result.stopped_early is True
    assert result.episodes_completed < 200
    assert len(result.evaluations) >= 1
    assert any((tmp_path / "ckpts").iterdir())


def test_checkpoint_roundtrip_and_experiment_tracker(tmp_path: Path) -> None:
    env = _make_gridworld(seed=42)
    agent = QLearning(16, 4, learning_rate=0.25, discount_factor=0.99, seed=11).fit(env, episodes=150)

    ckpt_dir = save_checkpoint(agent, tmp_path / "saved_q", metadata={"algo": "QLearning"})
    restored = QLearning(16, 4, learning_rate=0.25, discount_factor=0.99, seed=99)
    assert not np.allclose(agent.q_table, restored.q_table)

    manifest = load_checkpoint(restored, ckpt_dir)
    assert manifest["agent_class"] == "QLearning"
    np.testing.assert_allclose(restored.q_table, agent.q_table)
    np.testing.assert_array_equal(restored.visit_counts, agent.visit_counts)

    tracker = ExperimentTracker(tmp_path / "experiments")
    tracker.log_run("qlearn_seed11", config={"lr": 0.25}, metrics={"mean_return": 0.76}, agent=agent)
    tracker.log_run("baseline", config={"lr": 0.1}, metrics={"mean_return": 0.40})
    ranked = tracker.compare("mean_return")
    assert ranked[0][0] == "qlearn_seed11"


def test_three_layer_visualization(tmp_path: Path) -> None:
    q = np.zeros((16, 4), dtype=np.float64)
    q[:, 1] = 0.5  # Prefer right
    q[3, 2] = 0.9  # Right edge prefers down
    visits = np.ones((16, 4), dtype=np.int64) * 3

    # Layer 1: Zero-dependency terminal grids
    policy_txt = format_policy_grid(q, 4, 4, obstacles=[(1, 1)], goal=(3, 3))
    val_txt = format_value_grid(np.max(q, axis=1), 4, 4)
    assert "#" in policy_txt and "G" in policy_txt and "→" in policy_txt
    assert len(val_txt.splitlines()) == 4

    # Layer 2: Matplotlib + Agg
    pytest.importorskip("matplotlib")
    png_path = tmp_path / "curves.png"
    fig = plot_learning_curves(
        {"QLearning": [np.linspace(-1, 0.8, 30), np.linspace(-0.9, 0.75, 30)]},
        window=5,
        save_path=png_path,
    )
    assert png_path.exists() and png_path.stat().st_size > 0
    fig.clf()

    # Layer 3: Plotly standalone HTML
    pytest.importorskip("plotly")
    val_html = tmp_path / "values.html"
    pol_html = tmp_path / "policy.html"
    plot_value_heatmap(np.max(q, axis=1), 4, 4, save_html=val_html)
    plot_gridworld_policy(q, 4, 4, visit_counts=visits, obstacles=[(1, 1)], goal=(3, 3), save_html=pol_html)
    assert val_html.exists() and "V(s)" in val_html.read_text(encoding="utf-8")
    assert pol_html.exists() and "Greedy" in pol_html.read_text(encoding="utf-8")
