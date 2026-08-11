# CLAUDE.md — AI Assistant Notes

This file is for AI assistants (Claude Code, Cursor, etc.) operating in this
repo. The human-facing guide is `README.md`; this one lists non-obvious rules.

## Environment

- Python venv at `C:\Users\28422\Desktop\internship\RL\orca` (Python 3.11).
- Activate in PowerShell: `.\orca\Scripts\Activate.ps1`
- The upstream `orca_sim` package is installed editable from the parent repo.

## Public API boundaries

**Always import from the public surface:**

```python
from orca_sim import OrcaHandRightCubeOrientation, register_envs
```

**Do NOT import from** `orca_sim.scenes`, `orca_sim.assets`, `orca_sim.models.*`
unless you have a concrete reason — these are implementation details and may
change. The contract surface is:

- `orca_sim.envs.BaseOrcaHandEnv` (base class)
- `orca_sim.task_envs.OrcaHandRightCubeOrientation` (the cube task)
- `orca_sim.registry.register_envs` (Gymnasium registration)

**Never edit** files under `orca_sim/src/orca_sim/`. That is the upstream
package; changes there break `random_policy.py` and any consumer.

## The "is_success" signal is canonical

`info["is_success"]` (defined in `src/orca_sim/task_envs.py:243`) is the
authoritative success signal. Reward is a shaped proxy (`alignment` +
`lift_bonus` - `drop_penalty`) and may go up before success rate does.

- When reporting training progress, prefer `rollout/success_rate` over
  raw reward.
- When extending `SuccessRateCallback`, key off `info.get("is_success", 0)`,
  not `info["is_success"]` — base hand envs do not emit it.

## Render modes

| Use case | render_mode |
|---|---|
| Training (fastest) | `None` |
| Recording video | `"rgb_array"` (required by `VecVideoRecorder`) |
| Interactive viewer | `"human"` (needs a display; **do not** use inside training loops) |

On Windows headless / remote-desktop / SSH sessions, `human` will either
fail to open or open an invisible window. Default to `None`; the user can
opt into `rgb_array` for visual sanity checks.

## VecEnv on Windows

v1 uses `DummyVecEnv` only. `SubprocVecEnv` on Windows + MuJoCo has
known DLL-collision issues. If the user later wants speed:

```python
from stable_baselines3.common.vec_env import SubprocVecEnv
SubprocVecEnv([make_env(...) for _ in range(n)],
              start_method="spawn")
```

Test in isolation first; do not enable by default.

## EvalCallback needs render_mode=None

When constructing the eval env for `EvalCallback`, always pass
`render_mode=None` to the env factory. Otherwise the callback may try to
open a MuJoCo viewer during training and crash on headless boxes.

## observation_space.shape is the source of truth

Use `env.observation_space.shape[0]` and `env.action_space.shape[0]`
wherever dimensions appear. Do not hardcode 38, 51, or 17. The test in
`orca_sim/tests/test_registry.py` reports `obs_shape=(51,)` because it
includes an extra cube-related vector — trust the runtime attribute.

## Replay buffer

SAC saves `checkpoints/sac_replay_buffer.pkl` on exit (because
`save_replay_buffer=True` is set in `CheckpointCallback` AND
`model.save_replay_buffer` is called after `learn`). PPO has no buffer.

To resume SAC training later:

```python
model = SAC.load("checkpoints/sac_50000_steps.zip")
model.load_replay_buffer("checkpoints/sac_replay_buffer.pkl")
model.learn(total_timesteps=500_000)
```

## Config precedence

CLI flag > `configs/default.yaml` > hardcoded default in script. Always
use `resolve_arg(cli, yaml, default)` when wiring a hyperparameter.

## TensorBoard run names

`train_sac.py` defaults to `SAC_1`; `train_ppo.py` defaults to `PPO_1`.
If the same name is reused, TensorBoard will append `_1`, `_2`, ... to
the second run. Use distinct names per experiment
(`--tb-log-name SAC_seed0`, `--tb-log-name SAC_seed1`, ...) to keep
curves comparable.

## TensorBoard is the canonical progress monitor**

Long-running training loops buffer stdout and the user often cannot see
the output. **Always recommend TensorBoard first** for progress monitoring
before suggesting stdout tricks.

```bash
tensorboard --logdir rl_training/logs/tensorboard
# open http://localhost:6006
```

Key metrics (see README §2 for the table):
- `rollout/success_rate` — canonical learning signal
- `rollout/ep_rew_mean` — shaped reward
- `train/q_value_loss` — must not NaN
- `train/ent_coef` — SAC's auto-tuned entropy

If the user wants real-time stdout too, suggest either
`PYTHONUNBUFFERED=1` in the shell, or `sys.stdout.reconfigure(line_buffering=True)`
at the top of the training script. Do **not** add a tqdm progress bar to
SB3 — it requires monkey-patching `stable_baselines3` internals.

## When the user asks for "more training"

Edit `configs/default.yaml`:

```yaml
train:
  total_timesteps: 5_000_000
```

Or pass `--total-timesteps 5_000_000` on the CLI. Either works; the CLI
override is recommended for one-off experiments so the YAML stays at
the smoke-test value.

## Common failure modes

| Symptom | Likely cause | Fix |
|---|---|---|
| `No module named stable_baselines3` | venv not activated, or deps not installed | `pip install -r rl_training/requirements.txt` |
| `No module named orca_sim` | Wrong venv | Activate `.\orca\Scripts\Activate.ps1` |
| `GLFW could not initialize` | Headless / remote desktop | Drop `--render-mode human` |
| `NaN` in q_value_loss | LR too high, reward sparse | Lower `learning_rate` to `1e-4` |
| `SubprocVecEnv` import error | Windows | Switch to `DummyVecEnv` |
| `VecVideoRecorder` produces 0-byte file | ffmpeg missing | `pip install imageio-ffmpeg` |
| `stable_baselines3` < 2.2 | `ent_coef="auto"` may not work | Upgrade: `pip install -U stable-baselines3` |

## Out of scope

- Do **not** add sim2real randomization without explicit user request.
- Do **not** swap `MlpPolicy` for `CnnPolicy` (visual policy) — that is a
  separate project phase requiring new env wrappers.
- Do **not** introduce new RL libraries (Ray RLlib, Tianshou, CleanRL) —
  the user chose Stable-Baselines3.
- Do **not** add W&B / MLflow unless asked.
