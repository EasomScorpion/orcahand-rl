"""PPO training entrypoint for OrcaHandRightCubeOrientation-v2.

Used as a comparison baseline against SAC. Same CLI surface as train_sac.py.

Run from the repo root:
    python rl_training/train_ppo.py --total-timesteps 50000          # smoke
    python rl_training/train_ppo.py --total-timesteps 500000         # real run
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

from utils import (
    SuccessRateCallback,
    load_config,
    make_env,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO on ORCA cube reorientation.")
    parser.add_argument("--config", type=str, default=str(SCRIPT_DIR / "configs" / "default.yaml"))
    parser.add_argument("--env-id", type=str, default=None)
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--save-freq", type=int, default=None)
    parser.add_argument("--eval-freq", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--tb-log-name", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def resolve_arg(cli_value, yaml_value, hard_default):
    if cli_value is not None:
        return cli_value
    if yaml_value is not None:
        return yaml_value
    return hard_default


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    env_id = resolve_arg(args.env_id, cfg.get("env", {}).get("id"), "right_cube_orientation")
    seed = resolve_arg(args.seed, cfg.get("env", {}).get("seed"), 0)
    total_timesteps = resolve_arg(args.total_timesteps, cfg.get("train", {}).get("total_timesteps"), 50_000)
    save_freq = resolve_arg(args.save_freq, cfg.get("train", {}).get("save_freq"), 10_000)
    eval_freq = resolve_arg(args.eval_freq, cfg.get("train", {}).get("eval_freq"), 5_000)
    eval_episodes = resolve_arg(args.eval_episodes, cfg.get("train", {}).get("eval_episodes"), 5)
    tb_log_name = resolve_arg(args.tb_log_name, cfg.get("train", {}).get("tb_log_name_ppo"), "PPO_1")
    n_envs = cfg.get("train", {}).get("n_envs", 4)
    device = resolve_arg(args.device, cfg.get("train", {}).get("device"), "auto")

    ppo_cfg = cfg.get("ppo", {})

    print(f"[train_ppo] env_id={env_id}  seed={seed}  total_timesteps={total_timesteps}")
    print(f"[train_ppo] n_envs={n_envs}  save_freq={save_freq}  eval_freq={eval_freq}  device={device}")
    print(f"[train_ppo] PPO hyperparams: {ppo_cfg}")

    train_env: VecEnv = DummyVecEnv([make_env(env_id, seed=seed + i) for i in range(n_envs)])
    eval_env: VecEnv = DummyVecEnv([make_env(env_id, seed=seed + 10_000)])

    ckpt_dir = SCRIPT_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = SCRIPT_DIR / "logs" / "tensorboard"

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(ckpt_dir),
        log_path=str(ckpt_dir / "eval_logs_ppo"),
        eval_freq=max(eval_freq // n_envs, 1),
        n_eval_episodes=eval_episodes,
        deterministic=True,
        render=False,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=max(save_freq // n_envs, 1),
        save_path=str(ckpt_dir),
        name_prefix="ppo",
        save_replay_buffer=False,  # PPO has no replay buffer
        save_vecnormalize=False,
    )

    success_callback = SuccessRateCallback(window=100, verbose=1)

    policy_kwargs = {
        "net_arch": dict(
            pi=ppo_cfg.get("net_arch_pi", [256, 256]),
            vf=ppo_cfg.get("net_arch_vf", [256, 256]),
        ),
    }

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=ppo_cfg.get("learning_rate", 3e-4),
        n_steps=ppo_cfg.get("n_steps", 2048),
        batch_size=ppo_cfg.get("batch_size", 64),
        n_epochs=ppo_cfg.get("n_epochs", 10),
        gamma=ppo_cfg.get("gamma", 0.99),
        gae_lambda=ppo_cfg.get("gae_lambda", 0.95),
        clip_range=ppo_cfg.get("clip_range", 0.2),
        ent_coef=ppo_cfg.get("ent_coef", 0.0),
        policy_kwargs=policy_kwargs,
        seed=seed,
        device=device,
        verbose=1,
        tensorboard_log=str(tb_dir),
    )

    try:
        model.learn(
            total_timesteps=total_timesteps,
            tb_log_name=tb_log_name,
            callback=[eval_callback, checkpoint_callback, success_callback],
            progress_bar=False,
        )
    finally:
        model.save(str(ckpt_dir / "ppo_final"))
        train_env.close()
        eval_env.close()

    print(f"[train_ppo] done. Final model: {ckpt_dir / 'ppo_final.zip'}")


if __name__ == "__main__":
    main()
