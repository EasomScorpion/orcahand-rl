"""Shared utilities for the ORCA cube reorientation training scripts.

Provides:
    make_env(...)            -> callable for DummyVecEnv
    SuccessRateCallback      -> BaseCallback that logs rolling-100 success rate to TensorBoard
    load_config(path)        -> YAML loader with safe defaults
    resolve_env_id(short_id) -> map "right_cube_orientation" -> "OrcaHandRightCubeOrientation-v2"
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
import yaml
from stable_baselines3.common.callbacks import BaseCallback


# ----------------------------------------------------------------------------
# 4-tuple -> 5-tuple compat wrapper (Gymnasium 1.x API change)
# ----------------------------------------------------------------------------


class _LegacyStepWrapper(gym.Wrapper):
    """Restore the (obs, reward, terminated, truncated, info) 5-tuple contract.

    Gymnasium >= 1.0 collapses `terminated` and `truncated` into a single
    signal, but Stable-Baselines3 2.9 still expects the 5-tuple. We unwrap
    the env-side wrapper and re-emit the 5-tuple for SB3's `DummyVecEnv`.
    """

    def reset(self, **kwargs):  # type: ignore[override]
        result = self.env.reset(**kwargs)
        if isinstance(result, tuple) and len(result) == 2:
            return result
        # Some Gymnasium 1.x builds return only obs from reset()
        return result, {}

    def step(self, action):  # type: ignore[override]
        result = self.env.step(action)
        if len(result) == 5:
            return result
        if len(result) == 4:
            obs, reward, terminated, info = result
            truncated = bool(info.get("TimeLimit.truncated", False))
            return obs, reward, terminated, truncated, info
        raise RuntimeError(f"Unexpected env.step() return arity: {len(result)}")


# ----------------------------------------------------------------------------
# Environment factory
# ----------------------------------------------------------------------------

# Maps the short id used by random_policy.py / configs to the registered env id.
SHORT_TO_REGISTERED: dict[str, str] = {
    "right_cube_orientation": "OrcaHandRightCubeOrientation-v2",
    "right": "OrcaHandRight-v2",
    "left": "OrcaHandLeft-v2",
    "combined": "OrcaHandCombined-v2",
}

# Latest version pinned for fallback; matches orca_sim.versions.LATEST_VERSION.
LATEST_VERSION = "v2"


def _ensure_registered() -> None:
    """Idempotently register orca_sim envs into the Gymnasium registry."""
    from orca_sim import register_envs
    register_envs()


def resolve_env_id(env_id: str) -> str:
    """Return the registered Gymnasium env id.

    Accepts short ids ("right_cube_orientation"), unversioned full ids
    ("OrcaHandRightCubeOrientation"), and versioned full ids
    ("OrcaHandRightCubeOrientation-v2"). Appends "-v2" to unversioned ids,
    since Gymnasium >= 1.0 no longer auto-selects the latest version.
    """
    if env_id in SHORT_TO_REGISTERED:
        return SHORT_TO_REGISTERED[env_id]
    _ensure_registered()
    if env_id in gym.registry:
        return env_id
    if "-" not in env_id and (env_id + "-" + LATEST_VERSION) in gym.registry:
        return env_id + "-" + LATEST_VERSION
    return env_id


def make_env(
    env_id: str = "right_cube_orientation",
    seed: int | None = None,
    render_mode: str | None = None,
) -> Callable[[], gym.Env]:
    """Build a thunk that, when called, returns a fresh env instance.

    Accepts either a short id (e.g. "right_cube_orientation") or an
    already-resolved registered id (e.g. "OrcaHandRightCubeOrientation-v2").
    Compatible with DummyVecEnv: each thunk must create an independent env so
    that VecEnv can apply distinct seeds.
    """
    # Ensure the envs are registered before any thunk is called. This is
    # necessary because Gymnasium >= 1.0 does not auto-select a version, so
    # `gym.make` will fail if the registry is empty.
    _ensure_registered()
    registered_id = resolve_env_id(env_id)

    def _thunk() -> gym.Env:
        env = gym.make(registered_id, render_mode=render_mode)
        # Gymnasium 1.x returns 4-tuples; SB3 2.9 still wants 5-tuples.
        env = _LegacyStepWrapper(env)
        if seed is not None:
            env.reset(seed=seed)
            env.action_space.seed(seed)
        return env

    return _thunk


# ----------------------------------------------------------------------------
# Success-rate callback
# ----------------------------------------------------------------------------


class SuccessRateCallback(BaseCallback):
    """Track rolling success rate over the last 100 episodes during training.

    Reads ``info["is_success"]`` from the training VecEnv's infos at every
    rollout end. Logs ``rollout/success_rate`` to TensorBoard.

    Compatible with envs that do NOT expose ``is_success`` (degrades to 0).
    """

    def __init__(self, window: int = 100, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.window = window
        self._successes: deque[bool] = deque(maxlen=window)

    def _on_step(self) -> bool:
        infos = self.model.ep_info_buffer
        for info in infos:
            self._successes.append(bool(info.get("is_success", False)))
        return True

    def _on_rollout_end(self) -> None:
        if not self._successes:
            return
        rate = float(np.mean(self._successes))
        self.logger.record("rollout/success_rate", rate)
        if self.verbose:
            print(f"[success_rate@{len(self._successes)}] {rate:.3f}")


# ----------------------------------------------------------------------------
# Config loader
# ----------------------------------------------------------------------------


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file; returns {} if missing or empty."""
    path = Path(path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def get(d: dict[str, Any], key: str, default: Any = None) -> Any:
    """Dict.get with dotted-key support: get({"a": {"b": 1}}, "a.b") == 1."""
    cur: Any = d
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur
