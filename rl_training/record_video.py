"""Record a deterministic rollout of a trained model into an MP4.

Wraps the env in SB3's VecVideoRecorder, which needs render_mode="rgb_array"
on the underlying env. Output goes to --output (relative paths resolve next
to this script's directory).

Run from the repo root:
    python rl_training/record_video.py \
        --algo sac \
        --model-path rl_training/checkpoints/sac_final.zip \
        --output videos/sac_smoke.mp4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gymnasium as gym

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stable_baselines3.common.vec_env import DummyVecEnv, VecVideoRecorder

from orca_sim import register_envs
from utils import load_config, make_env, resolve_env_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record a deterministic rollout as MP4.")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--algo", type=str, required=True, choices=["sac", "ppo"])
    parser.add_argument("--env-id", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--video-length", type=int, default=None,
                        help="Max frames per recorded episode.")
    parser.add_argument("--output", type=str, default=None,
                        help="Output MP4 path; defaults to videos/<algo>_eval.mp4")
    parser.add_argument("--seed", type=int, default=0)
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

    register_envs()

    env_id = resolve_arg(args.env_id, cfg.get("env", {}).get("id"), "right_cube_orientation")
    registered_id = resolve_env_id(env_id)
    episodes = resolve_arg(args.episodes, cfg.get("video", {}).get("episodes"), 5)
    video_length = resolve_arg(args.video_length, cfg.get("video", {}).get("video_length"), 1000)

    # Always resolve the output path relative to SCRIPT_DIR (rl_training/),
    # not the user's CWD, so videos land in rl_training/videos/ predictably.
    if args.output:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = SCRIPT_DIR / output_path
    else:
        output_path = SCRIPT_DIR / "videos" / f"{args.algo}_eval.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.algo == "sac":
        from stable_baselines3 import SAC as Algo
    else:
        from stable_baselines3 import PPO as Algo

    print(f"[record_video] algo={args.algo}  env={registered_id}  episodes={episodes}  video_length={video_length}")
    print(f"[record_video] loading {args.model_path}")
    model = Algo.load(args.model_path, device="cpu")

    # VecVideoRecorder needs rgb_array; we keep render_mode="rgb_array".
    vec_env = DummyVecEnv([make_env(env_id, seed=args.seed, render_mode="rgb_array")])
    vec_env = VecVideoRecorder(
        vec_env,
        video_folder=str(output_path.parent),
        record_video_trigger=lambda step: step == 0,  # record the first rollout only
        video_length=video_length,
        name_prefix=output_path.stem,
    )

    obs = vec_env.reset()
    total_frames = 0
    for ep in range(episodes):
        done = [False]
        ep_len = 0
        while not done[0] and ep_len < video_length:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, _ = vec_env.step(action)
            ep_len += 1
        total_frames += ep_len
        if ep < episodes - 1:
            obs = vec_env.reset()
        print(f"[record_video] episode {ep + 1}/{episodes}  frames={ep_len}")

    vec_env.close()
    print(f"[record_video] done. Total frames={total_frames}. Look under {output_path.parent}.")


if __name__ == "__main__":
    main()
