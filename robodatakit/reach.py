"""Offline demonstrations and batched closed-loop evaluation for a planar reach task.

States are [position (m), velocity (m/s), target (m)] with two axes each.
The action at step t is a velocity command (m/s) applied after observing state t.
No simulator dependency, teacher command or future observation is needed for inference.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

ROBOT_TYPE = "robodatakit_point_reach_v1"
STATE_NAMES = ("x", "y", "vx", "vy", "gx", "gy")
ACTION_NAMES = ("ux", "uy")
FPS = 10
HORIZON = 32
HOLD_STEPS = 3
GOAL_TOLERANCE = 0.06
SPEED_TOLERANCE = 0.12
DEMO_SEED = 421
TRAIN_SIZE, VAL_SIZE = 64, 16
Policy = Callable[[np.ndarray], np.ndarray]


def _reset(seed: int, split: str, count: int) -> np.ndarray:
    # Separate streams keep the holdout independent even if seed == DEMO_SEED.
    streams = {"train": 0, "validation": 1, "in_domain": 2, "shifted": 3}
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(streams[split],)))
    state = np.zeros((count, len(STATE_NAMES)), dtype=np.float32)
    shifted = split == "shifted"
    limit = 0.90 if shifted else 0.60
    for row in state:
        row[:2] = rng.uniform(-0.45, 0.45, 2)
        while True:
            goal = rng.uniform(-limit, limit, 2)
            if shifted and np.max(np.abs(goal)) < 0.75:
                continue
            if np.linalg.norm(goal - row[:2]) >= 0.35:
                row[4:] = goal
                break
    return state


def step_reach(state: np.ndarray, command: np.ndarray) -> np.ndarray:
    """One 100 ms update. The table edge stops only outward normal velocity."""
    state = np.asarray(state, dtype=np.float32)
    command = np.asarray(command, dtype=np.float32)
    if state.ndim != 2 or state.shape[1] != len(STATE_NAMES):
        raise ValueError("state must have shape (batch, 6)")
    if command.shape != (len(state), len(ACTION_NAMES)):
        raise ValueError("command must have shape (batch, 2)")
    if not np.isfinite(state).all() or not np.isfinite(command).all():
        raise ValueError("state and command must be finite")
    velocity = 0.65 * state[:, 2:4] + 0.35 * np.clip(command, -1, 1)
    position = np.clip(state[:, :2] + velocity / FPS, -1, 1)
    outward = ((position == 1) & (velocity > 0)) | ((position == -1) & (velocity < 0))
    velocity[outward] = 0
    return np.concatenate((position, velocity, state[:, 4:]), axis=1)


def expert_policy(history: np.ndarray) -> np.ndarray:
    """Proportional position feedback with velocity damping and saturation."""
    state = history[:, -1]
    error = state[:, 4:] - state[:, :2]
    return np.clip(2.8 * error - 0.45 * state[:, 2:4], -1, 1)


def demonstrations() -> tuple[np.ndarray, np.ndarray]:
    """Return aligned (state_t, action_t), shaped [80, 32, 6] and [80, 32, 2]."""
    state = np.vstack(
        (_reset(DEMO_SEED, "train", TRAIN_SIZE), _reset(DEMO_SEED, "validation", VAL_SIZE))
    )
    states, commands = [], []
    for _ in range(HORIZON):
        command = expert_policy(state[:, None, :])
        states.append(state)
        commands.append(command)
        state = step_reach(state, command)
    return np.stack(states, axis=1), np.stack(commands, axis=1)


def _rollout(policy: Policy, state: np.ndarray, history: int) -> dict:
    # Left-pad with the first observation, then shift in simulated states only.
    window = np.repeat(state[:, None, :], history, axis=1)
    path = [state[0, :2].tolist()]
    held = np.zeros(len(state), dtype=np.int32)
    for _ in range(HORIZON):
        command = policy(window.copy())
        state = step_reach(state, command)
        window[:, :-1] = window[:, 1:]
        window[:, -1] = state
        path.append(state[0, :2].tolist())
        distance = np.linalg.norm(state[:, :2] - state[:, 4:], axis=1)
        speed = np.linalg.norm(state[:, 2:4], axis=1)
        settled = (distance <= GOAL_TOLERANCE) & (speed <= SPEED_TOLERANCE)
        held = np.where(settled, held + 1, 0)
    successes = int(np.count_nonzero(held >= HOLD_STEPS))
    return {
        "successes": successes,
        "trials": len(state),
        "rate": successes / len(state),
        "mean_final_distance": float(distance.mean()),
        "example": {"path": path, "goal": state[0, 4:].tolist()},
    }


def evaluate_reach(policy: Policy, *, history: int, seed: int = 1729, trials: int = 64) -> dict:
    """Evaluate a stateless [N,H,6] -> [N,2] policy on two fixed, unseen test suites.

    Success requires the last three post-action states to be within 6 cm of
    the goal at speed <= 0.12 m/s. Each suite has its own initial-state stream.
    """
    for name, value in (("history", history), ("trials", trials), ("seed", seed)):
        if type(value) is not int or value < (0 if name == "seed" else 1):
            raise ValueError(f"invalid {name}")
    return {
        split: _rollout(policy, _reset(seed, split, trials), history)
        for split in ("in_domain", "shifted")
    }
