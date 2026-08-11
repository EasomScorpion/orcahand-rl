"""SAC training entrypoint for OrcaHandRightCubeOrientation-v2.

Run from the repo root:
    python rl_training/train_sac.py --total-timesteps 50000          # smoke
    python rl_training/train_sac.py --total-timesteps 500000         # real run
    python rl_training/train_sac.py --config rl_training/configs/default.yaml

Resume from a checkpoint:
    python rl_training/train_sac.py --total-timesteps 500000 \
        --resume-from rl_training/checkpoints/sac_250000_steps.zip \
        --resume-buffer rl_training/checkpoints/sac_replay_buffer_250000_steps.pkl

Outputs:
    rl_training/checkpoints/sac_*.zip          periodic checkpoints
    rl_training/checkpoints/sac_final.zip      final model
    rl_training/checkpoints/sac_replay_buffer.pkl   replay buffer (SAC only)
    rl_training/logs/tensorboard/SAC_1/        TensorBoard logs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make `utils` importable when running as `python rl_training/train_sac.py`.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

from utils import (
    SuccessRateCallback,
    load_config,
    make_env,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SAC on ORCA cube reorientation.")
    parser.add_argument("--config", type=str, default=str(SCRIPT_DIR / "configs" / "default.yaml"))
    parser.add_argument("--env-id", type=str, default=None,
                        help="Short env id (e.g. right_cube_orientation) or full registered id.")
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--save-freq", type=int, default=None)
    parser.add_argument("--eval-freq", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--tb-log-name", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume-from", type=str, default=None,
                        help="Path to a .zip checkpoint to resume training from.")
    parser.add_argument("--resume-buffer", type=str, default=None,
                        help="Path to a replay buffer .pkl (SAC only). Use the "
                             "matching buffer for the checkpoint (e.g. "
                             "sac_replay_buffer_250000_steps.pkl).")
    return parser.parse_args()


def resolve_arg(cli_value, yaml_value, hard_default):
    """Priority: CLI > YAML > hardcoded default."""
    if cli_value is not None:
        return cli_value
    if yaml_value is not None:
        return yaml_value
    return hard_default


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    # Resolve effective hyperparameters with priority: CLI > YAML > default.
    env_id = resolve_arg(args.env_id, cfg.get("env", {}).get("id"), "right_cube_orientation")
    seed = resolve_arg(args.seed, cfg.get("env", {}).get("seed"), 0)
    total_timesteps = resolve_arg(args.total_timesteps, cfg.get("train", {}).get("total_timesteps"), 50_000)
    save_freq = resolve_arg(args.save_freq, cfg.get("train", {}).get("save_freq"), 10_000)
    eval_freq = resolve_arg(args.eval_freq, cfg.get("train", {}).get("eval_freq"), 5_000)
    eval_episodes = resolve_arg(args.eval_episodes, cfg.get("train", {}).get("eval_episodes"), 5)
    tb_log_name = resolve_arg(args.tb_log_name, cfg.get("train", {}).get("tb_log_name_sac"), "SAC_1")
    n_envs = cfg.get("train", {}).get("n_envs", 4)
    device = resolve_arg(args.device, cfg.get("train", {}).get("device"), "auto")

    sac_cfg = cfg.get("sac", {})

    print(f"[train_sac] env_id={env_id}  seed={seed}  total_timesteps={total_timesteps}")
    print(f"[train_sac] n_envs={n_envs}  save_freq={save_freq}  eval_freq={eval_freq}  device={device}")
    print(f"[train_sac] SAC hyperparams: {sac_cfg}")

    # Vectorized training env (no rendering during training).
    train_env: VecEnv = DummyVecEnv([make_env(env_id, seed=seed + i) for i in range(n_envs)])

    # Separate eval env. MUST be render_mode=None to avoid MuJoCo viewer being
    # instantiated inside the callback.
    eval_env: VecEnv = DummyVecEnv([make_env(env_id, seed=seed + 10_000)])

    ckpt_dir = SCRIPT_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = SCRIPT_DIR / "logs" / "tensorboard"

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(ckpt_dir),
        log_path=str(ckpt_dir / "eval_logs"),
        eval_freq=max(eval_freq // n_envs, 1),
        n_eval_episodes=eval_episodes,
        deterministic=True,
        render=False,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=max(save_freq // n_envs, 1),
        save_path=str(ckpt_dir),
        name_prefix="sac",
        save_replay_buffer=True,
        save_vecnormalize=False,
    )

    success_callback = SuccessRateCallback(window=100, verbose=1)

    if args.resume_from:
        # Resume from a saved checkpoint; keep its stored hyperparameters
        # (LR, gamma, etc.) instead of re-reading them from YAML.
        print(f"[train_sac] resuming from {args.resume_from}")
        if not Path(args.resume_from).exists():
            raise FileNotFoundError(f"--resume-from path does not exist: {args.resume_from}")
        model = SAC.load(args.resume_from, env=train_env, device=device)
        if args.resume_buffer:
            print(f"[train_sac] loading replay buffer from {args.resume_buffer}")
            if not Path(args.resume_buffer).exists():
                raise FileNotFoundError(f"--resume-buffer path does not exist: {args.resume_buffer}")
            model.load_replay_buffer(args.resume_buffer)
        else:
            print("[train_sac] warning: --resume-from used without --resume-buffer; "
                  "training will continue but the replay buffer is empty.")
    else:
        model = SAC(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=sac_cfg.get("learning_rate", 3e-4),
            buffer_size=sac_cfg.get("buffer_size", 1_000_000),
            learning_starts=sac_cfg.get("learning_starts", 10_000),
            batch_size=sac_cfg.get("batch_size", 256),
            gamma=sac_cfg.get("gamma", 0.99),
            tau=sac_cfg.get("tau", 0.005),
            ent_coef=sac_cfg.get("ent_coef", "auto"),
            train_freq=sac_cfg.get("train_freq", 1),
            gradient_steps=sac_cfg.get("gradient_steps", 1),
            policy_kwargs={"net_arch": sac_cfg.get("net_arch", [256, 256])},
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
        model.save(str(ckpt_dir / "sac_final"))
        try:
            model.save_replay_buffer(str(ckpt_dir / "sac_replay_buffer"))
        except Exception as exc:  # noqa: BLE001
            print(f"[train_sac] warning: could not save replay buffer: {exc}")
        train_env.close()
        eval_env.close()

    print(f"[train_sac] done. Final model: {ckpt_dir / 'sac_final.zip'}")


if __name__ == "__main__":
    main()
