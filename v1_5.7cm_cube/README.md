# OrcaHand V1 — Top-Down Grasp (5.7cm Cube)

PPO training for the OrcaHand V1 (17-joint tendon-driven hand) to grasp a 5.7cm cube
from above in MuJoCo simulation.

## Setup

Python 3.13 with the dependencies from `rf_learning/requirements.txt`:

```
gymnasium>=1.0
mujoco>=3.2
stable-baselines3>=2.4
numpy
pyyaml
tensorboard
```

The project requires the `orca_sim` package (included in the parent repo) for
the hand MJCF model and base environment class.

## Files in this version

| File | Purpose |
|------|---------|
| `scene_right_grasp_topdown.xml` | MuJoCo scene: hand model, 5.7cm cube, axis markers, keyframe |
| `orca_grasp_env.py` | Gymnasium environment (observations, rewards, termination) |
| `train_ppo_visual.py` | PPO training script with TensorBoard + success replay |

## Scene geometry

- **Hand orientation**: rot_x(-90°) — palm facing down (-Z), fingers pointing horizontal (+Y)
- **Tower offset**: pos=(0.04, 0.02, 0.07), quat=(0.7071, -0.7071, 0, 0)
- **Cube**: 5.7cm box at world (0.079, 0.19, 0.0285), free-floating with gravity

## Observation (47-dim)

- `qpos[:]` — all joint positions (hand + cube freejoint, 24-dim)
- `qvel[:]` — all joint velocities (23-dim)

## Action (17-dim)

Absolute joint position targets for the 17 STS3215 servos.

## Reward

| Component | Description |
|-----------|-------------|
| Contact | +0.05 per contact pair with cube |
| Lift | +5.0 proportional to cube height above initial (capped at lift_threshold=2cm) |
| Grasp bonus | +3.0 when cube lifted >2cm |
| Drop penalty | -2.0 if cube falls below drop_height (0.0 = floor) |
| Flexion | +0.15–0.50 for curling finger joints (higher when in contact) |
| Distance | -2.0 × avg fingertip distance + 3.0 × exp(-distance × 25) |

## Training

Headless training with periodic eval. The MuJoCo viewer stays open showing the
hand frozen; successful grasps are replayed in slow motion (2×, ~10s total).

```bash
# Train from scratch
mjpython rf_learning/train_ppo_visual.py

# Resume from latest checkpoint
mjpython rf_learning/train_ppo_visual.py --resume
```

Key flags: `--timesteps`, `--device`, `--eval-freq`, `--save-freq`, `--tb-port`

Metrics logged to `rf_learning/logs/` (TensorBoard at http://localhost:6006).
Checkpoints saved to `rf_learning/models/checkpoints/` every 100K steps and on interrupt.

## Results (from the 3.6cm cube — smaller cube training baseline)

The success rates below were achieved training on a **3.6cm cube** (the scene
in this version uses a **5.7cm cube** and has not been trained on yet).

| Steps | Success rate | Avg reward |
|-------|-------------|------------|
| 100K | 10% | 259 |
| 200K | 0%* | 366 |
| 300K | 30% | ~700 |
| 400K | 70% | 1406 |
| 500K | 70% | ~1300 |
| 550K | 80% | 1514 |

*Small eval sample (10 episodes); true rate estimated ~1–5% at 200K.
