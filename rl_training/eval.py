"""Evaluate a trained model on OrcaHandRightCubeOrientation-v2.

Loads a saved SB3 model (.zip) and rolls out N episodes deterministically.
Reports mean reward, success rate, mean alignment, mean episode length.

Run from the repo root:
    python rl_training/eval.py --algo sac --model-path rl_training/checkpoints/sac_final.zip --episodes 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from orca_sim import register_envs
from utils import load_config, resolve_env_id


ALGOS = {
    "sac": "stable_baselines3:SAC",
    "ppo": "stable_baselines3:PPO",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained model.")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--algo", type=str, required=True, choices=sorted(ALGOS))
    parser.add_argument("--env-id", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--render-mode", type=str, default=None,
                        choices=[None, "rgb_array", "human"],  # type: ignore[arg-type]
                        help="None (default), 'rgb_array' for offscreen, 'human' for interactive viewer.")
    return parser.parse_args()


def resolve_arg(cli_value, yaml_value, hard_default):
    if cli_value is not None:
        return cli_value
    if yaml_value is not None:
        return yaml_value
    return hard_default


def main() -> None:
    args = parse_args()
    cfg = load_config(SCRIPT_DIR / "configs" / "default.yaml")

    register_envs()  # idempotent; safe to call repeatedly

    env_id = resolve_arg(args.env_id, cfg.get("env", {}).get("id"), "right_cube_orientation")
    episodes = resolve_arg(args.episodes, cfg.get("eval", {}).get("episodes"), 20)
    seed = resolve_arg(args.seed, cfg.get("eval", {}).get("seed"), 42)
    registered_id = resolve_env_id(env_id)

    if args.algo == "sac":
        from stable_baselines3 import SAC as Algo
    else:
        from stable_baselines3 import PPO as Algo

    print(f"[eval] algo={args.algo}  env={registered_id}  episodes={episodes}  seed={seed}")
    print(f"[eval] loading {args.model_path}")
    model = Algo.load(args.model_path, device="cpu")

    env = gym.make(registered_id, render_mode=args.render_mode)

    rewards: list[float] = []
    successes: list[bool] = []
    alignments: list[float] = []
    ep_lengths: list[int] = []

    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        ep_reward = 0.0
        ep_len = 0
        last_info = info
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += float(reward)
            ep_len += 1
            last_info = info
        # Read final alignment from the last non-None info even if terminated by drop.
        if "red_face_up_alignment" in last_info:
            alignments.append(float(last_info["red_face_up_alignment"]))
        rewards.append(ep_reward)
        successes.append(bool(last_info.get("is_success", False)))
        ep_lengths.append(ep_len)

    env.close()

    print("\n=== Eval summary ===")
    print(f"  episodes           = {episodes}")
    print(f"  mean_reward        = {np.mean(rewards):+.3f}  (std {np.std(rewards):.3f})")
    print(f"  success_rate       = {np.mean(successes) * 100:.1f}%")
    print(f"  mean_alignment     = {np.mean(alignments):+.3f}")
    print(f"  mean_episode_length= {np.mean(ep_lengths):.1f}  (std {np.std(ep_lengths):.1f})")


if __name__ == "__main__":
    main()
