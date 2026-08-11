# RL 训练 — ORCA 方块重定向

本目录是上游 `orca_sim` 包中 `OrcaHandRightCubeOrientation-v2` 环境的
**强化学习训练流水线**。**不会修改上游 `orca_sim` 包的任何文件**。

> 目标：用 SAC/PPO 等算法训练灵巧手策略，让 ORCA 右手把红色立方体转到红色面朝上。
> 训练结束标志：`info["is_success"]` 在 100 个回合里的滚动成功率 ≥ 0.5。

## 目录速览

| 文件 / 目录 | 作用 |
|---|---|
| `train_sac.py` | 训练 **SAC**（off-policy，主算法） |
| `train_ppo.py` | 训练 **PPO**（on-policy，对照基线） |
| `eval.py` | 加载已训练模型跑评估（打印奖励 / 成功率 / 对齐度） |
| `record_video.py` | 用已训练模型录一段 MP4 |
| `utils.py` | 共享的 env 工厂、`SuccessRateCallback`、配置加载器 |
| `configs/default.yaml` | 超参和训练规模的**唯一源头**（改一个数字就能切规模） |
| `requirements.txt` | 除 `orca_sim` 之外的 Python 依赖 |
| `README.md` | 本文件（给人看的） |
| `CLAUDE.md` | 给 AI 助手看的避坑指南（Claude Code / Cursor 等） |
| `logs/tensorboard/` | TensorBoard 训练日志 |
| `checkpoints/` | 保存的 `.zip` 模型 + SAC 的 replay buffer |
| `videos/` | 录好的 MP4 视频 |

---

## 1. 安装（一次性）

激活已有的 venv（PowerShell）：

```powershell
cd C:\Users\28422\Desktop\internship\RL
.\orca\Scripts\Activate.ps1
```

然后安装本目录需要的额外依赖（假设 `orca_sim` 已经按可编辑模式装好了）：

```powershell
pip install -r rl_training\requirements.txt
```

会自动装上：`stable-baselines3`、`tensorboard`、`imageio`、`imageio-ffmpeg`、`pyyaml`、`moviepy`。

---

## 2. 看训练进度：TensorBoard（推荐！）

> 这是**最重要的部分**。训练脚本默认会把进度写到 stdout，但长时间训练时
> stdout 经常被缓冲/截断；**TensorBoard 实时画曲线，是看训练最靠谱的方式**。

### 启动方法

**第一步**：开第一个终端，启动 TensorBoard：

```powershell
.\orca\Scripts\Activate.ps1
cd C:\Users\28422\Desktop\internship\RL
tensorboard --logdir rl_training\logs\tensorboard
```

正常输出类似：

```
Serving TensorBoard on localhost; to expose to the network, use a proxy.
TensorBoard 2.x.x at http://localhost:6006 (Press CTRL+C to quit)
```

**第二步**：浏览器打开 <http://localhost:6006>

**第三步**：开第二个终端，跑训练（命令见下面第 3 节）。跑起来后回到浏览器，
刷新或等几秒，曲线就会动。

> TensorBoard 一次能同时显示**多个 run**。SAC 和 PPO 的曲线会同时出现，
> 方便对比。如果多个 run 重名会自动加后缀。

### 要看的关键指标

| TensorBoard 字段 | 含义 | 健康的样子 |
|---|---|---|
| `rollout/ep_rew_mean` | 最近 100 episode 的平均奖励 | 起步可能为负，应该**逐步上升** |
| `rollout/success_rate` | 最近 100 episode 的成功比例（**最权威**） | 50k 步可能仍是 0；500k 步应明显上升 |
| `eval/mean_reward` | EvalCallback 独立评估的平均奖励 | 应当和 `rollout/ep_rew_mean` 同向 |
| `train/q_value_loss` | Q 网络的 MSE 损失（SAC） | **不能 NaN**，过大说明学习率太高 |
| `train/ent_coef` | SAC 自动调整的熵系数 | 自动从大值收缩向 0 |
| `train/policy_gradient_loss` | PPO 的策略梯度损失（PPO） | 数量级 ≈ 1e-4 |

> **怎么算"训练成功"**：看 `rollout/success_rate` ≥ 0.5。奖励只是塑形信号，
> 真正"学会了"的标志是成功率。

### 想要 stdout 也能实时刷

如果就想在终端看进度不想开浏览器，可以在每个 `train_*.py` 顶部加一行
（不需要重写训练循环）：

```python
import sys
sys.stdout.reconfigure(line_buffering=True)
```

或者在 shell 里设环境变量 `PYTHONUNBUFFERED=1`：

```powershell
$env:PYTHONUNBUFFERED = "1"
python rl_training\train_sac.py --total-timesteps 50000
```

但**强烈建议还是开 TensorBoard**，曲线比 stdout 直观 10 倍。

---

## 3. 快速上手

### 3.1 SAC 冒烟测试（≤ 5 分钟，50k 步）

```powershell
python rl_training\train_sac.py --total-timesteps 50000
```

预期产物：

- `rl_training\checkpoints\sac_*_steps.zip`（至少 1 个）
- `rl_training\checkpoints\sac_final.zip`
- `rl_training\logs\tensorboard\SAC_1\`（用第 2 节的命令看曲线）

### 3.2 评估冒烟模型

```powershell
python rl_training\eval.py --algo sac `
    --model-path rl_training\checkpoints\sac_final.zip `
    --episodes 20
```

打印 `mean_reward`、`success_rate`、`mean_alignment`、`mean_episode_length`。
50k 步时 `success_rate` 可能还是 0（仅用来验证 pipeline，没真学到东西）。

### 3.3 给冒烟模型录个视频

```powershell
python rl_training\record_video.py --algo sac `
    --model-path rl_training\checkpoints\sac_final.zip `
    --output videos\sac_smoke.mp4
```

打开 `rl_training\videos\sac_smoke.mp4` 看效果。即使只跑了 50k 步，
手的抓握动作通常已经能看出来一些。

### 3.4 正式训练（20–40 分钟，500k 步）

```powershell
python rl_training\train_sac.py --total-timesteps 500000
```

另开终端开 TensorBoard 看（见第 2 节）。重点关注 `rollout/success_rate` 是否在
最后 100 episode 升到 ≥ 0.3。

### 3.5 PPO 对照（同 50k 步）

```powershell
python rl_training\train_ppo.py --total-timesteps 50000
```

然后用同样的方式评估和录视频（把 `--algo sac` 换成 `--algo ppo`）。
灵巧手 reorientation 任务里 SAC 通常学得更快、最终成功率更高。

### 3.6 训练完成后的标准验收流程（1 分钟）

正式训练跑完后，**强烈建议**按顺序跑这三步。整个流程加起来不到 1 分钟：

**第一步：备份最终模型**（避免下次训练把它覆盖）

```powershell
copy rl_training\checkpoints\sac_final.zip rl_training\checkpoints\sac_500k.zip
```

之后如果你再开一次训练，新的 `sac_final.zip` 会覆盖现有的，但 `sac_500k.zip`
这个备份永远在。养成"训练完先复制一份"的习惯。

**第二步：跑评估看数字**

```powershell
python rl_training\eval.py --algo sac `
    --model-path rl_training\checkpoints\sac_500k.zip `
    --episodes 50
```

打印 `mean_reward`、`success_rate`、`mean_alignment`、`mean_episode_length`。
50 个 episode 的统计比冒烟时的 20 个更稳。

**第三步：录视频眼睛验收**

```powershell
python rl_training\record_video.py --algo sac `
    --model-path rl_training\checkpoints\sac_500k.zip `
    --output videos\sac_500k.mp4
```

打开 `rl_training\videos\sac_500k.mp4` 看效果。**注意 `--model-path` 用的是
备份后的 `sac_500k.zip`，不是 `sac_final.zip`**——这样无论以后怎么训练，
这次录的视频对应的模型永远不会被改。

**对比冒烟和正式训练**：

```powershell
python rl_training\record_video.py --algo sac `
    --model-path rl_training\checkpoints\sac_final_smoke.zip `
    --output videos\sac_smoke_vs_500k.mp4
```

冒烟模型录的视频（`videos\sac_smoke.mp4`）和正式训练录的（`videos\sac_500k.mp4`）
放一起看，就能直观看到策略进步了多少。

> 录视频不繁琐，只在你想看的时候才录。日常评估用 `eval.py`（打印数字）就够了。

---

## 4. 加大规模

编辑 `configs\default.yaml`，把 `train.total_timesteps` 调大：

```yaml
train:
  total_timesteps: 5000000   # ~ 一天，CPU
```

或者 CLI 临时覆盖：

```powershell
python rl_training\train_sac.py --total-timesteps 5000000
```

跑多 seed 对比：

```powershell
python rl_training\train_sac.py --total-timesteps 500000 --seed 0 --tb-log-name SAC_seed0
python rl_training\train_sac.py --total-timesteps 500000 --seed 1 --tb-log-name SAC_seed1
python rl_training\train_sac.py --total-timesteps 500000 --seed 2 --tb-log-name SAC_seed2
```

不同 `--tb-log-name` 会在 TensorBoard 里显示成 3 条独立曲线，便于对比。

---

## 5. CLI 参数速查

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--config` | `configs/default.yaml` | YAML 配置文件路径 |
| `--env-id` | `right_cube_orientation` | 短名；也可写完整注册名 |
| `--total-timesteps` | 50_000 | 覆盖 YAML 里的 `train.total_timesteps` |
| `--seed` | 0 | 主随机种子 |
| `--save-freq` | 10_000 | CheckpointCallback 保存间隔（步数） |
| `--eval-freq` | 5_000 | EvalCallback 评估间隔（步数） |
| `--eval-episodes` | 5 | 每次评估跑几个 episode |
| `--tb-log-name` | `SAC_1` / `PPO_1` | TensorBoard run 名称 |
| `--device` | `auto` | `cpu`、`cuda` 或 `auto` |

`eval.py` / `record_video.py` 的参数看各自的 `--help`。

### 配置优先级

1. **CLI 参数**（最高）
2. `configs\default.yaml` 里的值
3. 脚本里的硬编码默认（最低）

所以 `--total-timesteps 500000` 永远会盖过 YAML。

---

## 6. 常见问题

- **`No module named stable_baselines3`** — venv 没激活或依赖没装。在激活的 venv 里 `pip install -r rl_training\requirements.txt`。
- **`No module named orca_sim`** — venv 创建位置不对。重新在 `C:\Users\28422\Desktop\internship\RL\orca` 下建 venv，并在仓库根目录跑 `uv pip install -e orca_sim`。
- **看不到 MuJoCo viewer / "GLFW could not initialize"** — 当前是无显示（headless）或远程桌面。训练用 `render_mode=None`；录视频用 `rgb_array`；**不要**在训练循环里用 `human`。
- **看不到训练进度 / 想看曲线** — 立刻去开 TensorBoard（见第 2 节）。这才是看 RL 训练的标准姿势。
- **`train/q_value_loss` NaN** — 奖励太稀疏或学习率太高。把 YAML 里的 `learning_rate` 降到 `1e-4` 重跑。
- **`imageio-ffmpeg` 缺失** — `pip install imageio-ffmpeg`（已经在 requirements.txt 里）。
- **`SubprocVecEnv` 在 Windows 上崩** — 已知问题，本项目只用 `DummyVecEnv`。详见 `CLAUDE.md`。
- **`moviepy` 缺失** — `pip install moviepy`（VecVideoRecorder 需要）。

---

## 8. `checkpoints/` 目录里的文件都啥意思

训练跑完后（以 SAC 50k 步为例），`checkpoints\` 里会看到这些文件：

```
checkpoints/
├── sac_10000_steps.zip            # 第 10k 步时的策略
├── sac_20000_steps.zip            # 第 20k 步时的策略
├── sac_30000_steps.zip
├── sac_40000_steps.zip
├── sac_50000_steps.zip            # 最后一次 CheckpointCallback 触发时的策略
├── sac_final.zip                  # 训练结束时的最终策略（会被下次训练覆盖）
├── sac_replay_buffer_10000_steps.pkl   # 第 10k 步时的 SAC replay buffer
├── sac_replay_buffer_20000_steps.pkl
├── sac_replay_buffer_30000_steps.pkl
├── sac_replay_buffer_40000_steps.pkl
├── sac_replay_buffer_50000_steps.pkl
├── sac_replay_buffer.pkl          # 训练结束时的最终 replay buffer（也会被覆盖）
├── best_model.zip                 # EvalCallback 评估下来"最好"的那个策略
└── eval_logs/                     # EvalCallback 的评估明细（npz）
```

### 各种 .zip 是干嘛的

| 文件 | 谁生成的 | 能不能用来继续训练 | 能不能用来评估/录视频 |
|---|---|---|---|
| `sac_<N>_steps.zip` | `CheckpointCallback` 每 `--save-freq` 步存一次 | ✅ 能加载后继续 `learn()` | ✅ 能直接给 `eval.py` / `record_video.py` 用 |
| `sac_final.zip` | `learn()` 退出时保存 | ✅ | ✅ **但下次训练会被覆盖** |
| `best_model.zip` | `EvalCallback` 跟踪的"评估最优"策略 | ⚠️ 能但一般不推荐 | ✅ **最推荐**：这个就是验证集上表现最好的版本 |
| `sac_replay_buffer*.pkl` | SAC 每 `--save-freq` 步存的 replay buffer | ⚠️ SAC 专属；用于 `model.load_replay_buffer()` 接着训 | ❌ 不能直接喂给 `eval.py` |

### 怎么选模型

- **想看"训练到现在的最终策略"**：用 `sac_final.zip`
- **想看"训练过程中出现过的最好策略"**：用 `best_model.zip`（推荐用于汇报/演示）
- **想看"中间某一刻的策略"**：用 `sac_<N>_steps.zip`（比如 `sac_50000_steps.zip` 就是最后一次 checkpoint）
- **想接着训练**：`sac_<N>_steps.zip` + 对应 `sac_replay_buffer_<N>_steps.pkl`：

```python
from stable_baselines3 import SAC
model = SAC.load("checkpoints/sac_50000_steps.zip")
model.load_replay_buffer("checkpoints/sac_replay_buffer_50000_steps.pkl")
model.learn(total_timesteps=500_000)
```

PPO 没有 replay buffer，PPO 的 `checkpoints\` 里就只剩 `*.zip`，没有 `.pkl`。

### 磁盘占用警告 ⚠️

SAC 的 replay buffer 在 1M 容量（YAML 默认值）下占 **约 850 MB / 个**。
你刚才的 50k 步跑完，`checkpoints\` 里有 5 个 buffer = **4.2 GB**。

500k 步训练会按 `save_freq=10000` 触发 50 次，buffer 文件数 = 50，总共 **~42 GB**。

如果你磁盘紧张，可以：

1. **临时改成更小的 buffer**（牺牲一些样本效率）：
   ```yaml
   # configs/default.yaml
   sac:
     buffer_size: 100000   # 1M → 100k，约 85 MB/个
   ```
2. **改大 `save_freq`**，少存几个 checkpoint：
   ```powershell
   python rl_training\train_sac.py --save-freq 50000
   ```
   500k 步 / 50k = 只存 10 个 checkpoint + buffer，约 8.5 GB。
3. **每次训练完手动清理旧的 checkpoint**，只留 `sac_final.zip` + `best_model.zip` + 最新一份 buffer：
   ```powershell
   # PowerShell：只保留 final / best / 最新 buffer
   Remove-Item rl_training\checkpoints\sac_*_steps.zip
   Remove-Item rl_training\checkpoints\sac_replay_buffer_*_steps.pkl
   ```

### eval_logs/ 子目录

`EvalCallback` 每次评估会往 `eval_logs\` 里写一个 npz，里面有这次评估的
episode 奖励、长度、`is_success` 等明细。一般**不需要看**，只是 SB3 的默认行为；
如果你想自定义评估分析（比如算 reward 的中位数），可以读这些 npz。

---

## 7. 下一步（v1 不做，写在这里备用）

- **域随机化**（sim2real 准备）—— 底层环境已经支持方块位置随机化，从那里扩展。
- **视觉策略** —— 把 MLP 换成 `CnnPolicy`，等本体感知 baseline 稳定了再做。
- **行为克隆** —— 收集遥操作专家轨迹，再做微调。
- **W&B / MLflow** —— 与 TensorBoard 并行加上。
- **更大的网络 / 多 seed 网格搜索** —— 500k+ 步的训练会受益。