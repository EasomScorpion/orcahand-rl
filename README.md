# ORCA 灵巧手强化学习训练

本仓库基于上游仿真包
[`orca_sim`](https://github.com/orcahand/orca_sim)，构建针对 ORCA 灵巧手的
强化学习训练流水线。目标是训练一条策略，使其能够在手中完成方块重定向
—— 即旋转一个红色立方体，让红色面朝上 —— 训练环境为
`OrcaHandRightCubeOrientation`。

仿真包以第三方依赖的形式被本仓库使用，不会对其进行修改。所有训练代码、
配置和工具均位于 `rl_training/`。

---

## 目录结构

```
.
├── orca_sim/         上游仿真包（只读 fork，不做修改）
│   ├── src/orca_sim/        环境、注册器、模型资源
│   ├── tests/
│   ├── random_policy.py     冒烟测试入口
│   └── README.md            上游文档
│
├── rl_training/      训练流水线（本项目自有内容）
│   ├── train_sac.py         SAC 训练入口
│   ├── train_ppo.py         PPO 训练入口
│   ├── eval.py              策略评估
│   ├── record_video.py      录制回放为 MP4
│   ├── utils.py             共享的 env 工厂、callback、配置加载器
│   ├── configs/default.yaml 超参的唯一来源
│   ├── requirements.txt
│   ├── README.md            训练流水线详细文档
│   ├── checkpoints/         保存的策略与 SAC replay buffer
│   ├── logs/tensorboard/    训练日志
│   └── videos/              录制好的回放
│
├── orca/             本地 Python 虚拟环境（不入库）
└── README.md         本文件
```

---

## 任务与算法

- **环境**：`OrcaHandRightCubeOrientation`
  （Gymnasium 注册 ID 为 `right_cube_orientation`）
- **算法**：SAC（off-policy，主算法）与 PPO（on-policy，对照基线）
- **框架**：[Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- **成功标准**：最近 100 episode 的 `info["is_success"]` 滚动成功率
  达到 0.5 以上

环境返回的奖励是由对齐度、抬升奖励和掉落惩罚共同构成的塑形信号。
它可能在成功率尚未上升时就开始增长，因此训练进度的汇报应以成功率为准，
而非原始奖励。

---

## 安装

本项目在 Windows + Python 3.11 环境下开发与测试。以下命令假设运行在
PowerShell 会话中。

```powershell
cd C:\Users\28422\Desktop\internship\RL

uv venv orca --python 3.11
.\orca\Scripts\Activate.ps1

uv pip install -e orca_sim
pip install -r rl_training\requirements.txt
```

`uv` 的安装方式见 https://docs.astral.sh/uv/getting-started/installation/。

---

## 运行流水线

### 冒烟测试

50k 步的运行通常在五分钟内完成，足以验证流水线是否通畅。

```powershell
python rl_training\train_sac.py --total-timesteps 50000
```

### 通过 TensorBoard 观察训练进度

长时间训练在 stdout 上的输出经常被缓冲或截断。TensorBoard 是观察训练
过程的推荐方式。

在第一个终端中启动：

```powershell
tensorboard --logdir rl_training\logs\tensorboard
```

浏览器打开 http://localhost:6006。在第二个终端中启动训练；第一批 rollout
写入后曲线即会显示。

最值得关注的指标包括：

- `rollout/success_rate` —— 最能反映学习效果的核心指标
- `rollout/ep_rew_mean` —— 塑形奖励的均值
- `eval/mean_reward` —— EvalCallback 给出的独立评估奖励
- `train/q_value_loss` —— SAC 的 Q 网络损失，不应出现 NaN
- `train/ent_coef` —— SAC 自动调节的熵系数

### 评估已保存的策略

```powershell
python rl_training\eval.py --algo sac `
    --model-path rl_training\checkpoints\sac_final.zip `
    --episodes 20
```

### 录制回放视频

```powershell
python rl_training\record_video.py --algo sac `
    --model-path rl_training\checkpoints\sac_final.zip `
    --output rl_training\videos\sac_smoke.mp4
```

### 完整规模的训练

500k 步的运行在 CPU 上通常需要 20 到 40 分钟。

```powershell
python rl_training\train_sac.py --total-timesteps 500000
```

---

## 约定

上游 `orca_sim` 包在本项目中按黑盒方式使用。`orca_sim/src/orca_sim/` 下的
修改不应被合入；任何新的环境行为都应在 `rl_training/` 中实现。

`orca_sim` 的公开 API 仅包含三个入口：

```python
from orca_sim import OrcaHandRightCubeOrientation, register_envs
```

对应的内部约定为：

- `orca_sim.envs.BaseOrcaHandEnv` —— 基类
- `orca_sim.task_envs.OrcaHandRightCubeOrientation` —— 方块任务
- `orca_sim.registry.register_envs` —— Gymnasium 注册

超参的解析优先级为：CLI 参数最高，其次为 `configs/default.yaml`，
最后是脚本中的硬编码默认。可配置值在接入时应统一使用
`resolve_arg(cli, yaml, default)` 辅助函数。

在 Windows 平台上，本项目仅使用 `DummyVecEnv`。`SubprocVecEnv` 在 Windows
上与 MuJoCo 存在已知的 DLL 冲突问题，训练脚本未将其暴露。评估环境必须
使用 `render_mode=None` 构造，以避免在训练过程中打开 viewer；在无显示
或远程桌面环境下，`render_mode="human"` 会失败或仅打开不可见窗口。

SAC 的 replay buffer 体积较大，在一百万容量默认值下每个 checkpoint 约
850 MB。以默认保存频率跑完 500k 步会生成约 42 GB 的 buffer 文件。关于
磁盘占用的管理建议，请参阅 [`rl_training/README.md`](./rl_training/README.md)。

---

## 进一步阅读

- 训练流水线、超参与故障排查：[`rl_training/README.md`](./rl_training/README.md)
- 上游仿真包 API：[`orca_sim/README.md`](./orca_sim/README.md)
- 给 AI 助手的协作者笔记：`rl_training/CLAUDE.md`
  （本地维护，不入库）

---

## 许可与致谢

`orca_sim` 子目录派生自
[orcahand/orca_sim](https://github.com/orcahand/orca_sim)，沿用其原始
许可协议。本仓库中的训练流水线为本项目自有内容。
