<p align="center">
  <img src="https://huggingface.co/datasets/fracapuano/blogs/resolve/main/orca_sim.png" alt="orca_sim 标题" width="600"/>
</p>


`orca_sim` 为 ORCA 手部提供仿真环境。
您可以立即前往 [orcahand.com](https://www.orcahand.com/) 开始构建您的 ORCA 手部。

## 安装

我们建议在虚拟环境中使用 Python 3.11。
您可以使用 `uv` 创建虚拟环境（[如何安装 uv](https://docs.astral.sh/uv/getting-started/installation/)）：

```bash
uv venv orca --python 3.11
orca\Scripts\activate
\\source orca/bin/activate

uv pip install orca_sim
```

或者，您也可以使用 `conda`（[如何安装 conda](https://www.anaconda.com/docs/getting-started/miniconda/install)）：
```bash
conda create -n orca python=3.11 -y
conda activate orca
python -m pip install orca_sim
```
由于我们正在持续迭代 `orca_sim`，您可以从源码构建以获取最新的 `main` 分支版本，从而与最新的开发进展保持同步。

```bash
git clone https://github.com/orcahand/orca_sim
cd orca_sim && uv pip install -e .
```

> [!WARNING] 
我们仍在（大量地）迭代这个包。如果您需要稳定性，建议使用 PyPi 上的发行版本（`pip install orca_sim`）。

## 快速上手

`orca_sim` 遵循 [Gymnasium](https://gymnasium.farama.org/) API，并使用 [Mujoco](https://mujoco.readthedocs.io/en/stable/overview.html) 进行物理仿真和渲染。
您可以通过以下方式实例化一个包含单手（或双手）的环境：

```python
from orca_sim import OrcaHandRight  # 或 OrcaHandLeft、OrcaHandCombined

env = OrcaHandRight()
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```
不同手部的"扩展"版本包含额外的物体（包括惯性属性），例如相机支架、U2D2 控制板和风扇。

### 手部版本管理

默认情况下，任何环境都会使用最新且完全受支持的本体文件。

```python
from orca_sim import OrcaHandRight, OrcaHandRightExtended

env = OrcaHandRight()  # 最新版本的标准右手
extended_env = OrcaHandRightExtended()  # 最新版本的扩展版右手
```

`orca_sim` 将不同的手部版本存储在带版本号的 `scenes/` 和 `models/` 目录下。必要时您仍然可以显式指定较旧的版本：

```python
from orca_sim import OrcaHandCombinedExtended

env = OrcaHandCombinedExtended(version="v1")  # 加载 v1 版本的手部
```

请参阅我们的 [`random_policy.py`](random_policy.py) 示例，了解如何实例化 ORCA 手部并与之交互。

## 示例任务：手内立方体朝向控制

`orca_sim` 现在还附带一个任务级示例，它在右手的基础上增加了一个自由浮动的立方体，其中一个目标面被涂成红色：

```python
from orca_sim import OrcaHandRightCubeOrientation

env = OrcaHandRightCubeOrientation(version="v2", render_mode="human")
obs, info = env.reset(seed=0)
```

默认情况下，任务会重置为掌心向上、手掌张开的姿势，立方体静止于掌心，红色面朝下。您还可以在保持任务未完成的前提下，随机化立方体的初始朝向：

```python
env = OrcaHandRightCubeOrientation(
    version="v2",
    initial_red_face="random",
    cube_pos_xy_jitter=0.01,
)
obs, info = env.reset(seed=0)
```

如果您希望在环境构建初期保持完全确定性，可以直接使用标称重置，并在之后添加随机化：

```python
env = OrcaHandRightCubeOrientation(version="v2")

nominal = env.nominal_reset_options()
obs, info = env.reset(options=nominal)

randomized = env.sample_randomized_reset_options(
    seed=0,
    initial_red_face="random",
    cube_pos_xy_jitter=0.01,
)
obs, info = env.reset(options=randomized)
```

该实现经过刻意拆分，使其同时可作为移植模板使用：

- 任务场景位于 [`src/orca_sim/scenes/v2/scene_right_cube_orientation.xml`](src/orca_sim/scenes/v2/scene_right_cube_orientation.xml)，它将现有的手部 MJCF 与单个任务立方体组合在一起。
- 掌心向上的标称手部姿势和掌内立方体的生成位置现已写入任务专属的场景/模型文件中，因此直接在 MuJoCo 中打开该 XML 即可看到预期的初始设置。
- 任务逻辑位于 [`src/orca_sim/task_envs.py`](src/orca_sim/task_envs.py)，包括重置时立方体的随机化以及针对自定义 MJCF 布局的可选手部姿势覆盖。
