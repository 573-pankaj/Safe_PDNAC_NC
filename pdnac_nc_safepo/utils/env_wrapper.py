"""
Safety-Gymnasium environment helpers.

Why this file exists
--------------------
* Safety-Gymnasium's `step()` returns a 6-tuple `(obs, reward, cost, term, trunc, info)`,
  which is different from standard Gymnasium's 5-tuple. Our agent code only
  needs to know there's a `cost` channel — it does not care which library
  produced the env.
* We optionally support rendering (`render_mode='human'`) for visual training
  inspection, which is what the user asked for.
* We also fall back to a generated "fake" cost when running on a vanilla
  Mujoco env (e.g. `Hopper-v4`) so the same code can be smoke-tested without
  Safety-Gymnasium installed. In that case the fake cost is `mean(a^2)`,
  matching the original PDNAC-NC code's control-effort safety constraint.
"""
from __future__ import annotations

import warnings
from typing import Optional, Tuple

import numpy as np


def _is_safety_env_id(env_id: str) -> bool:
    """Detect Safety-Gymnasium env ids without importing the package."""
    return env_id.startswith("Safety") or "Safe" in env_id.split("-")[0]


def make_safety_env(env_id: str, seed: int = 0,
                    render_mode: Optional[str] = None,
                    cost_threshold_fallback: float = 0.25):
    """
    Construct a Safety-Gymnasium env or a Mujoco env with a synthetic cost.

    Args:
        env_id: e.g. 'SafetyPointGoal1-v0', 'SafetyAntVelocity-v1', 'Hopper-v4'.
        seed: integer seed used by env.reset(seed=...).
        render_mode: one of None, 'human', 'rgb_array'. 'human' opens a window.
        cost_threshold_fallback: per-step cost threshold for the fake cost
            channel when env_id is not a Safety-Gymnasium env.

    Returns:
        SafeEnvAdapter wrapping the underlying env, plus the seeded initial obs.
    """
    if _is_safety_env_id(env_id):
        try:
            import safety_gymnasium
        except ImportError as e:
            raise ImportError(
                "Safety-Gymnasium is required for env_id starting with 'Safety'. "
                "Install with: pip install safety-gymnasium"
            ) from e
        env = safety_gymnasium.make(env_id, render_mode=render_mode)
        adapter = SafeEnvAdapter(env, kind="safety_gymnasium",
                                 cost_threshold_fallback=cost_threshold_fallback)
    else:
        try:
            import gymnasium as gym
        except ImportError as e:
            raise ImportError("gymnasium is required") from e
        env = gym.make(env_id, render_mode=render_mode)
        adapter = SafeEnvAdapter(env, kind="gymnasium",
                                 cost_threshold_fallback=cost_threshold_fallback)
    adapter.reset(seed=seed)
    return adapter


class SafeEnvAdapter:
    """
    Wraps either a Safety-Gymnasium env or a vanilla Gymnasium env behind a
    common API:

        obs, info = adapter.reset(seed=...)
        obs, reward, cost, terminated, truncated, info = adapter.step(action)

    `cost` is always a Python float. For Safety-Gymnasium envs it comes
    straight from the env. For vanilla envs we synthesise it as
    `mean(action^2)` so the code can still smoke-test.
    """

    def __init__(self, env, kind: str, cost_threshold_fallback: float = 0.25):
        self.env = env
        self.kind = kind
        self.cost_threshold_fallback = cost_threshold_fallback

        # Forward common attributes
        self.observation_space = env.observation_space
        self.action_space = env.action_space
        try:
            self.spec = env.spec
        except AttributeError:
            self.spec = None
        # Best-effort detection of episode horizon for cost-budget conversion
        self.max_episode_steps = (
            getattr(self.spec, "max_episode_steps", None)
            if self.spec is not None else None
        ) or 1000

    # ------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            obs, info = self.env.reset(seed=seed)
        else:
            obs, info = self.env.reset()
        return obs, info

    # ------------------------------------------------------------------
    def step(self, action) -> Tuple[np.ndarray, float, float, bool, bool, dict]:
        if self.kind == "safety_gymnasium":
            obs, reward, cost, terminated, truncated, info = self.env.step(action)
        else:
            obs, reward, terminated, truncated, info = self.env.step(action)
            # Synthetic cost: control-effort, equals 1 above threshold (binary)
            cost = float(np.mean(np.square(np.asarray(action))) >
                         self.cost_threshold_fallback)
            info = dict(info)
            info.setdefault("synthetic_cost", True)
        return obs, float(reward), float(cost), bool(terminated), bool(truncated), info

    def render(self):
        return self.env.render()

    def close(self):
        return self.env.close()
