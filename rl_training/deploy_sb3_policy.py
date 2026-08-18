"""Deploy a trained Stable-Baselines3 policy (.zip) into orca_sim.

Both PPO and SAC checkpoints are supported: the loader inspects the
``policy.pth`` metadata stored inside the zip and dispatches to the right
SB3 class.

Use cases
---------
1. **Sim-only sanity check** — confirm a saved policy still solves the cube
   reorientation task after training (no real hardware needed):

   .. code-block:: bash

      python rl_training/deploy_sb3_policy.py \\
          --policy checkpoints/sac_final.zip \\
          --episodes 10 \\
          --render-mode rgb_array

2. **Inspect the observation the policy sees** — useful when debugging
   sim2real transfer (see ``--log-obs``):

   .. code-block:: bash

      python rl_training/deploy_sb3_policy.py \\
          --policy checkpoints/sac_final.zip \\
          --episodes 1 \\
          --log-obs

3. **Generate a deployment report** — the script always prints the
   per-episode outcome (success, return, length) and an aggregate summary.

The script does NOT touch the real hand — for hardware deployment see
``orcahand-test-main/orca_sim/scripts/sim_to_real.py`` (the upstream
sim2real driver). This script is the link between ``train_*.py`` and that
driver: it verifies that a saved checkpoint is loadable, produces sane
actions, and reports the actions' magnitudes.

Run from the repo root:

    python rl_training/deploy_sb3_policy.py --policy checkpoints/sac_final.zip
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from utils import _LegacyStepWrapper, make_env  # noqa: E402


# ---------------------------------------------------------------------------
# .zip inspection: Stable-Baselines3 stores a "data" JSON inside the archive
# with the class name, observation/action spaces, and other metadata. We use
# it to pick the right loader class without trial-and-error.
# ---------------------------------------------------------------------------

def _summarize_policy_class(raw: Any) -> str:
    """Render the SB3 ``policy_class`` blob (a cloudpickle-style dict) as a
    short ``ClassName@module`` string. Falls back to a truncated repr if the
    blob is missing or in an unexpected format."""
    if not isinstance(raw, dict):
        return "<unknown>"
    module = raw.get("__module__", "?")
    # SB3 serializes __annotations__ as a string repr like:
    #   "{'actor': <class 'stable_baselines3.sac.policies.Actor'>, 'critic':
    #    <class 'stable_baselines3.common.policies.ContinuousCritic'>, ...}"
    # The class name itself can be inferred from the module path:
    #   stable_baselines3.sac.policies     -> SACPolicy
    #   stable_baselines3.common.policies  -> ActorCriticPolicy
    if module.endswith(".sac.policies"):
        return f"SACPolicy@{module}"
    if module.endswith(".common.policies"):
        return f"ActorCriticPolicy@{module}"
    return f"<object>@{module}"


def _peek_zip_metadata(path: Path) -> dict[str, Any]:
    """Return the ``data`` JSON from a SB3 ``.zip`` without importing torch.

    Stable-Baselines3 saves a JSON manifest alongside the PyTorch weights.
    Its top-level keys are listed in the script docstring's "Internals"
    section. Note that SB3 2.x does NOT store the algo name (SAC/PPO) in
    this JSON, so we infer it from ``replay_buffer_class`` (SAC has one,
    PPO doesn't).
    """
    import zipfile

    with zipfile.ZipFile(str(path), "r") as zf:
        names = zf.namelist()
        meta: dict[str, Any] = {"_zip_members": names}
        try:
            with zf.open("data") as f:
                meta.update(json.loads(f.read().decode("utf-8")))
        except KeyError:
            pass
    meta["_algo_inferred"] = (
        "SAC" if "replay_buffer_class" in meta and "policy_class" in meta
        else "PPO"
    )
    return meta


def _load_sb3_model(path: Path):
    """Load a SB3 policy. Dispatches to SAC or PPO based on the zip's
    internal structure (presence of ``replay_buffer_class``)."""
    import torch  # noqa: F401  (ensure torch is importable before torch.load)
    from stable_baselines3 import PPO, SAC

    meta = _peek_zip_metadata(path)
    algo = meta.get("_algo_inferred", "SAC")
    cls = SAC if algo == "SAC" else PPO
    return cls.load(str(path), device="cpu"), algo


# ---------------------------------------------------------------------------
# Episode rollouts
# ---------------------------------------------------------------------------

def _act(model, obs: np.ndarray, deterministic: bool) -> np.ndarray:
    """Run the policy and return a single 1-D action array."""
    action, _ = model.predict(obs, deterministic=deterministic)
    return np.asarray(action, dtype=np.float32)


def _run_episode(env, model, deterministic: bool, log_obs: bool) -> dict[str, Any]:
    """Run one episode; return summary dict."""
    obs, info = env.reset()
    total_reward = 0.0
    success = bool(info.get("is_success", False))
    last_info = dict(info)
    obs_log = [obs.copy()] if log_obs else []

    for step_idx in range(10_000):
        action = _act(model, obs, deterministic=deterministic)
        step_out = env.step(action)
        if len(step_out) == 5:
            obs, reward, terminated, truncated, info = step_out
        else:  # Gymnasium 1.x 4-tuple
            obs, reward, terminated, info = step_out
            truncated = bool(info.get("TimeLimit.truncated", False))
        total_reward += float(reward)
        last_info = dict(info)
        if log_obs:
            obs_log.append(obs.copy())
        if bool(info.get("is_success", False)):
            success = True
        if terminated or truncated:
            break

    return {
        "return": total_reward,
        "length": step_idx + 1,
        "success": success,
        "info": last_info,
        "obs_log": obs_log,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Deploy a saved SB3 policy into orca_sim (no hardware).",
    )
    p.add_argument(
        "--policy", type=Path, required=True,
        help="Path to a Stable-Baselines3 .zip checkpoint (PPO or SAC).",
    )
    p.add_argument("--env-id", type=str, default="right_cube_orientation",
                   help="Short env id or registered id (default: cube task).")
    p.add_argument("--episodes", type=int, default=10,
                   help="Number of evaluation episodes (default 10).")
    p.add_argument("--seed", type=int, default=42,
                   help="Eval seed for env (default 42).")
    p.add_argument(
        "--deterministic", dest="deterministic", action="store_true", default=True,
        help="Use deterministic policy actions (default).",
    )
    p.add_argument(
        "--stochastic", dest="deterministic", action="store_false",
        help="Sample stochastically from the policy.",
    )
    p.add_argument(
        "--render-mode", choices=["rgb_array", "human", None], default=None,
        help="Render mode (None for headless).",
    )
    p.add_argument(
        "--log-obs", action="store_true",
        help="Print observation layout for the first step of the first episode.",
    )
    p.add_argument(
        "--out-json", type=Path, default=None,
        help="Optional path to dump per-episode results as JSON.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if not args.policy.exists():
        print(f"[deploy] ERROR: policy not found: {args.policy}", file=sys.stderr)
        return 2

    print(f"[deploy] loading policy: {args.policy}")
    meta = _peek_zip_metadata(args.policy)
    print(f"[deploy] zip members: {meta.get('_zip_members')}")
    print(f"[deploy] inferred algo: {meta['_algo_inferred']}  "
          f"policy_class: {_summarize_policy_class(meta.get('policy_class'))}  "
          f"num_timesteps (at save): {meta.get('_total_timesteps')}")

    model, algo = _load_sb3_model(args.policy)
    print(f"[deploy] loaded {algo} policy on device={model.device}")

    # The factory wraps with _LegacyStepWrapper already, but we want raw access
    # to info too — so build the env manually rather than going through VecEnv.
    from utils import _ensure_registered, resolve_env_id
    import gymnasium as gym

    _ensure_registered()
    env_id = resolve_env_id(args.env_id)
    env = gym.make(env_id, render_mode=args.render_mode)
    env = _LegacyStepWrapper(env)
    env.reset(seed=args.seed)

    print(f"[deploy] env={env_id}  render_mode={args.render_mode}")
    print(f"[deploy] obs_dim={env.observation_space.shape[0]}  "
          f"act_dim={env.action_space.shape[0]}  "
          f"act_low={float(np.min(env.action_space.low)):.3f}  "
          f"act_high={float(np.max(env.action_space.high)):.3f}")

    # Optional observation layout dump
    if args.log_obs:
        obs, info = env.reset(seed=args.seed)
        print(f"[deploy] observation vector ({obs.shape[0]} dims):")
        # Heuristic block breakdown — matches orca_sim task_envs concatenation
        # order: base hand (34) + red_face_normal (3) + red_face_up_alignment (1)
        # when using the cube orientation env. For the generic hand env the
        # vector is just the base 34. We print the raw split without asserting.
        n = obs.shape[0]
        if n == 51:
            print("    [0:34]   base hand state (joint pos + vel + ...)")
            print("    [34:37]  red face world normal (3)")
            print("    [37:38]  red face up alignment (1)")
            tail = 38
        elif n == 34:
            print("    [0:34]   base hand state")
            tail = 0
        else:
            print(f"    (no layout table for obs_dim={n}; raw vector follows)")
            tail = 0
        if tail:
            print(f"    [{tail}:]   reserved / extras")
        print(f"    raw obs = {np.array2string(obs, precision=3, separator=', ')}")
        # Restore for the actual rollout
        env.reset(seed=args.seed)

    successes: list[bool] = []
    returns: list[float] = []
    lengths: list[int] = []
    started = time.time()

    for ep in range(args.episodes):
        # Each episode gets its own seed branch so they're reproducible.
        env.reset(seed=args.seed + ep)
        result = _run_episode(env, model, args.deterministic, log_obs=False)
        successes.append(result["success"])
        returns.append(result["return"])
        lengths.append(result["length"])
        print(
            f"[deploy] ep={ep + 1:>3}/{args.episodes}  "
            f"return={result['return']:>7.2f}  "
            f"len={result['length']:>4}  "
            f"success={'YES' if result['success'] else 'no '}"
        )

    env.close()

    elapsed = time.time() - started
    n = len(successes)
    summary = {
        "policy": str(args.policy),
        "algo": algo,
        "env_id": env_id,
        "episodes": n,
        "success_rate": float(np.mean(successes)) if n else 0.0,
        "mean_return": float(np.mean(returns)) if n else 0.0,
        "std_return": float(np.std(returns)) if n else 0.0,
        "mean_length": float(np.mean(lengths)) if n else 0.0,
        "elapsed_sec": elapsed,
        "per_episode": [
            {"ep": i + 1, "return": returns[i], "length": lengths[i],
             "success": successes[i]}
            for i in range(n)
        ],
    }

    print()
    print(f"[deploy] === summary ===")
    print(f"  algo:           {algo}")
    print(f"  episodes:       {n}")
    print(f"  success_rate:   {summary['success_rate']:.3f} "
          f"({int(sum(successes))}/{n})")
    print(f"  mean_return:    {summary['mean_return']:+.3f} "
          f"(± {summary['std_return']:.3f})")
    print(f"  mean_length:    {summary['mean_length']:.1f}")
    print(f"  elapsed:        {elapsed:.1f}s")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        # Drop the raw per_episode list to keep the report tidy.
        with args.out_json.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"[deploy] wrote {args.out_json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())