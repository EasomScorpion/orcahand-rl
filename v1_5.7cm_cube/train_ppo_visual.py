"""Train PPO — viewer always open, frozen hand, replay successes in slow motion."""

import argparse
import json
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

RF_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RF_DIR.parent))

import numpy as np
from env.orca_grasp_env import OrcaHandRightGrasp

DEFAULT_SCENE = str(RF_DIR / "mujoco" / "scene_right_grasp_topdown.xml")
DEFAULT_TOWER_QUAT = (0.7071, -0.7071, 0.0, 0.0)
DEFAULT_TOWER_POS = (0.04, 0.02, 0.07)

CHECKPOINT_DIR = RF_DIR / "models" / "checkpoints"


def _latest_checkpoint():
    if not CHECKPOINT_DIR.exists():
        return None
    models = sorted(CHECKPOINT_DIR.glob("ppo_grasp_*.zip"))
    if not models:
        return None
    stem = models[-1].stem
    vecnorm = CHECKPOINT_DIR / f"vec_normalize_{stem.split('_')[-1]}.pkl"
    meta = CHECKPOINT_DIR / f"meta_{stem.split('_')[-1]}.json"
    return str(models[-1]), str(vecnorm), str(meta)


def main():
    parser = argparse.ArgumentParser(description="Train PPO — viewer always open")
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scene", type=str, default=DEFAULT_SCENE)
    parser.add_argument("--delta", action="store_true", default=False)
    parser.add_argument("--tower-quat", type=float, nargs=4, default=DEFAULT_TOWER_QUAT)
    parser.add_argument("--tower-pos", type=float, nargs=3, default=DEFAULT_TOWER_POS)
    parser.add_argument("--eval-freq", type=int, default=25_000)
    parser.add_argument("--n-eval-episodes", type=int, default=10)
    parser.add_argument("--save-freq", type=int, default=100_000)
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--tb-port", type=int, default=6006)
    args = parser.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

    def make_env(render_mode=None):
        return OrcaHandRightGrasp(
            render_mode=render_mode,
            scene_path=args.scene,
            delta_actions=args.delta,
            tower_quat=tuple(args.tower_quat),
            tower_pos=tuple(args.tower_pos),
        )

    # Headless training env.
    train_env = DummyVecEnv([lambda: make_env(None)])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    # Persistent viewer env — stays open the whole time.
    view_env = make_env("human")
    view_env.reset()

    total_steps = 0
    iteration = 0

    if args.resume:
        ckpt = _latest_checkpoint()
        if ckpt is None:
            print("No checkpoint found, starting from scratch.")
            model = PPO(
                "MlpPolicy", train_env, verbose=1, device=args.device, seed=args.seed,
                tensorboard_log=str(RF_DIR / "logs"), n_steps=2048, batch_size=64,
                n_epochs=10, learning_rate=1e-4, gamma=0.99, gae_lambda=0.95,
                clip_range=0.2, ent_coef=0.005,
            )
        else:
            model_path, vecnorm_path, meta_path = ckpt
            model = PPO.load(model_path, env=train_env, device=args.device)
            train_env = VecNormalize.load(vecnorm_path, train_env)
            with open(meta_path) as f:
                meta = json.load(f)
            total_steps = meta["total_steps"]
            iteration = meta["iteration"]
            print(f"Resumed from {model_path} — {total_steps:,} steps, iteration {iteration}")
    else:
        model = PPO(
            "MlpPolicy", train_env, verbose=1, device=args.device, seed=args.seed,
            tensorboard_log=str(RF_DIR / "logs"), n_steps=2048, batch_size=64,
            n_epochs=10, learning_rate=1e-4, gamma=0.99, gae_lambda=0.95,
            clip_range=0.2, ent_coef=0.005,
        )

    print(f"Scene:       {args.scene}")
    print(f"Device:      {args.device}")
    print(f"Steps:       {args.timesteps:,}")
    print(f"Eval freq:   every {args.eval_freq:,} steps ({args.n_eval_episodes} episodes)")
    print(f"Save freq:   every {args.save_freq:,} steps")
    print(f"TensorBoard: http://localhost:{args.tb_port}")
    if total_steps > 0:
        print(f"Resuming:    from step {total_steps:,}")
    print()

    # TensorBoard.
    logdir = str(RF_DIR / "logs")
    tb_proc = subprocess.Popen(
        [sys.executable, "-m", "tensorboard.main", "--logdir", logdir,
         "--port", str(args.tb_port), "--bind_all"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    if args.tb_port > 0:
        webbrowser.open(f"http://localhost:{args.tb_port}")

    def save_checkpoint(steps):
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        model.save(str(CHECKPOINT_DIR / f"ppo_grasp_{steps}"))
        train_env.save(str(CHECKPOINT_DIR / f"vec_normalize_{steps}.pkl"))
        meta = {"total_steps": total_steps, "iteration": iteration}
        with open(CHECKPOINT_DIR / f"meta_{steps}.json", "w") as f:
            json.dump(meta, f)
        model.save(str(RF_DIR / "models" / "ppo_grasp"))
        train_env.save(str(RF_DIR / "models" / "vec_normalize.pkl"))
        print(f"  [Checkpoint saved at {steps:,} steps]")

    def run_eval():
        """Run eval episodes headlessly. Return stats + best success qpos for replay."""
        eval_env = make_env(None)
        best_qpos = None
        best_reward = -float("inf")
        successes = 0
        ep_rewards = []

        for _ in range(args.n_eval_episodes):
            obs, _ = eval_env.reset()
            ep_reward = 0.0
            ep_qpos = [eval_env.data.qpos.copy()]
            for _ in range(200):
                mean = train_env.obs_rms.mean.copy()
                var = train_env.obs_rms.var.copy()
                obs_norm = (obs - mean) / np.sqrt(var + 1e-8)
                action, _ = model.predict(obs_norm[None, :], deterministic=False)
                obs, reward, terminated, truncated, info = eval_env.step(action[0])
                ep_reward += reward
                ep_qpos.append(eval_env.data.qpos.copy())
                if terminated or truncated:
                    if bool(info.get("is_success")):
                        successes += 1
                        if ep_reward > best_reward:
                            best_reward = ep_reward
                            best_qpos = ep_qpos
                    ep_rewards.append(ep_reward)
                    break

        eval_env.close()
        return {
            "successes": successes,
            "episodes": len(ep_rewards),
            "avg_reward": np.mean(ep_rewards) if ep_rewards else 0.0,
            "best_qpos": best_qpos,
        }

    def replay_success(qpos_list):
        """Replay a successful episode in the viewer at ~5s, loop twice."""
        n = len(qpos_list)
        delay = 5.0 / max(n, 1)
        for _ in range(2):
            for qpos in qpos_list:
                view_env.data.qpos[:] = qpos
                import mujoco
                mujoco.mj_forward(view_env.model, view_env.data)
                view_env.render()
                time.sleep(delay)

    last_save = total_steps
    try:
        while total_steps < args.timesteps:
            steps_this = min(args.eval_freq, args.timesteps - total_steps)
            model.learn(
                total_timesteps=steps_this,
                reset_num_timesteps=False,
                progress_bar=True,
            )
            total_steps += steps_this
            iteration += 1

            stats = run_eval()
            s = stats["successes"]
            n = stats["episodes"]
            rate = s / n if n > 0 else 0.0

            print(
                f"[{total_steps:>8,} steps | iter {iteration:>3}] "
                f"eval: {s}/{n} success ({rate:.1%}) | "
                f"avg reward: {stats['avg_reward']:.1f}"
            )

            # Replay success or just keep the viewer showing the current frozen state.
            if stats["best_qpos"] is not None:
                print(f"  >>> Replaying successful grasp (2x slow-mo)...")
                replay_success(stats["best_qpos"])
                # Reset view_env to a neutral state so it's not stuck mid-grasp.
                view_env.reset()

            if total_steps - last_save >= args.save_freq:
                save_checkpoint(total_steps)
                last_save = total_steps

    except KeyboardInterrupt:
        print("\nTraining interrupted.")
        save_checkpoint(total_steps)

    save_checkpoint(total_steps)
    print(f"Done. Model saved to rf_learning/models/ppo_grasp.zip")
    train_env.close()
    view_env.close()
    tb_proc.terminate()
    tb_proc.wait()


if __name__ == "__main__":
    main()
