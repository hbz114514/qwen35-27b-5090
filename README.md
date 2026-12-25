# 在启智平台部署 Qwen3.5-27B，并用 Isaac Lab 训练连续动作策略

[启智 V3 操作手册](QIZHI_V3.md) 包含 Affordance 多任务训练、空间热图、双手参数、真机步骤评分和仿真测评。使用 bash v3.sh 启动，旧版入口保留。

只需要 GPTQ INT4 文本服务时，完成第 1 节即可。已有官方 INT4 权重和 48 GB 4090 时，可按下方步骤直接训练连续动作策略。原有的 H100 BF16 SFT 和 4090 NF4 PPO 流程见第 2 至 4 节。两条训练路线均由策略模型自行采样，训练前先停止 vLLM。

本分支 `cluster/4090-ppo-h100-sft` 支持单节点多卡，原来的 RTX 5090 单卡版本保留在 `main`。下表给出首次申请资源的建议，尚未在启智平台实卡验证。

| 作业 | 建议申请的 GPU | 如何确认作业完成 |
| --- | --- | --- |
| GPTQ INT4 文本服务 | 同一节点的 2 张 RTX 4090 24 GB | 默认配置下，`smoke` 输出 `PASS: INT4 chat completion on TP=2` 并正常退出 |
| GPTQ LoRA SFT | 1 张 48 GB 4090 | `smoke-int4` 通过，正式训练后生成 `sft/READY` |
| GPTQ 在线 PPO | 同一节点 2 张 4090，第一张 48 GB | 生成 `ppo/READY` |
| 连续动作 SFT | 1 张 H100 80 GB | 生成 `$RUN_ROOT/sft/READY` |
| Isaac Lab 在线 PPO | 同一节点的 3 张 RTX 4090 | 日志中有 `mean reward` 和 `last loss`，且生成 `$RUN_ROOT/ppo/READY` |

## 使用视频区间标注做时序 SFT

[启智 V2 操作手册](QIZHI_V2.md) 包含旧模型评估、多任务训练、恢复、三任务多种子仿真和录像推理命令。

视频任务使用独立的 `temporal-int4` 入口。配置文件中的 `TEMPORAL_ROOT` 指向归档根目录，`MODEL_ROOT` 指向已有 `int4/` 的目录，`RUN_ROOT` 指向新的输出目录。节点需要安装 FFmpeg。训练环境与下文的 `setup-int4` 相同。

```bash
bash train.sh setup-int4
bash train.sh inspect-int4
set -o pipefail
bash train.sh temporal-int4 2>&1 | tee temporal.log
```

脚本读取 `Experiments/*/qwen_time_*/labels.json`，检查训练与留出序列是否重叠。只使用 TACO 和 ARCTIC 的 `part=train` 视频。每行包含 `ds`、`seq`、`k`、`video`、`n`、`step`、`part` 和 `intervals`。每个区间依次保存起始帧、结束帧、左右边界截断标记，结束帧不包含在区间内。检查命令会从各数据源各解码一个样本，可在下载模型期间执行。

默认按序列分域平衡采样，每次取一个窗口，按标注步长最多采样 16 帧，70% 的窗口优先覆盖区间边界。冻结 Qwen3.5 视觉编码器，将每帧的特征池化为 4 个向量后按时间顺序送入 GPTQ 语言模型。训练注意力 LoRA 和三通道分类头，分别预测逐帧活动状态、起点和终点。该任务使用二元交叉熵，边界标签以 4 帧为标准差做高斯平滑。截断边界不生成正峰值。

首次打印 `SFT step=1` 前，脚本会检查损失、梯度及 LoRA 和分类头的参数变化。第 1 步、之后每 250 步和训练结束时，脚本将适配器、分类头和元数据写到 `$RUN_ROOT/temporal/step-*/`。V2 支持断点恢复、留出集评估和仿真录像推理，分类头不能直接供下文的机器人 PPO 使用。

## 已下载 GPTQ INT4 时，直接在 4090 上训练连续动作

以下命令在启智平台的仓库目录中执行。请保留原来的 `config.local` 和 `MODEL_ROOT`。新环境 `.sft-int4` 与部署环境分开，脚本只读取 `$MODEL_ROOT/int4`。如尚未下载权重，请先按第 1 节完成配置、安装和 `bash deploy.sh int4`。

```bash
git pull --ff-only
bash train.sh setup-int4
bash train.sh smoke-int4
```

当 `SFT_DATA` 留空时，测试使用一条内置样本。填入有效路径后，测试使用数据集第一条记录。它先对照小型浮点矩阵检查 GPTQ 解包和输入梯度，再加载真实模型，执行一次前向、反向和优化器更新。看到 `PASS: GPTQ LoRA + head update` 表示 LoRA 和动作头均有变化。测试只在内存中更新参数，不会生成正式训练结果。

正式训练前，编辑 `config.local`。将 `RUN_ROOT` 填为新的实验目录，`SFT_DATA` 填为示范数据的 JSONL 绝对路径。按任务填写 `TASK` 和 `INSTRUCTION`。每行必须包含一维数值向量 `obs` 和 `action`，动作分量范围为 [-1, 1]。输入文本长度上限为 1024 个 token。此入口只训练连续动作，暂不接收聊天记录或图片。

```json
{"obs":[0.01,0.0,-0.02,0.04],"action":[0.1]}
```

```bash
set -o pipefail
bash train.sh sft-int4 2>&1 | tee sft-int4.log
```

SFT 使用第一张可见 GPU，每步一条样本，训练注意力层的 `q_proj` 和 `v_proj` LoRA（rank 8）及动作头。训练结束后检查 `$RUN_ROOT/sft/` 中的 `adapter/`、`head.pt` 和 `READY`。只有最后一轮的参数会保存。请保留原始权重和这些文件。

继续 PPO 时沿用同一 `RUN_ROOT`，按第 2 节填写 `ISAAC_PYTHON` 并申请同一节点的两张卡。第一张可见卡运行策略和价值网络，第二张运行 Isaac Lab。脚本会检查基座版本、任务、指令及输入输出维度。

```bash
bash train.sh sim-test
bash train.sh ppo-int4
```

`sft-int4` 和 `ppo-int4` 仅支持仓库固定版本的 Qwen3.5-27B-GPTQ-Int4。加载器跳过视觉编码器和语言输出头，前馈层以 INT4 保存，每次矩阵乘法临时解包一层，并在反向传播时重新解包以计算输入梯度。这种 PyTorch 实现减少了常驻显存，但会增加计算开销。无需另装 GPTQModel。出现量化格式或分组检查错误时，请先用 `bash deploy.sh int4` 重新校验已有分片。单卡显存不足时请释放占卡进程或改用更大显存的卡，调整部署参数 `TP` 不影响训练。

## 1. 在两张 RTX 4090 上验证 INT4 文本服务

以下命令均在云端 Linux x86_64 节点执行。每项作业只需启动一次脚本，由脚本安排各进程使用的 GPU。建议选择 Ubuntu 22.04 或 24.04，准备 Python 3.11、venv、Git、curl 和编译工具。建议分配至少 96 GB 系统内存和 8 GiB 容器共享内存。若要完成部署和训练，建议在共享 SSD 上预留至少 200 GB，另计仿真资产和训练数据。

### 配置共享目录和 CUDA 版本

先进入共享 SSD 上的工作目录。节点需要能访问 GitHub、PyPI 和 Hugging Face 文件服务。克隆私有仓库时使用已授权的 Git 凭证。

```bash
git clone -b cluster/4090-ppo-h100-sft https://github.com/hbz114514/qwen35-27b-5090.git qwen35-4090
cd qwen35-4090
cp -n config.example config.local
nvidia-smi
nano config.local
```

首次部署只需填写 `MODEL_ROOT`，并根据节点驱动确认 `CUDA_BUILD`。脚本直接读取 `config.local`，请沿用[配置模板](config.example) 的 Bash 语法，等号两侧不要留空格。训练数据路径可以暂时留空。

| 配置项 | 首次部署时的设置 |
| --- | --- |
| `MODEL_ROOT` | 填写共享 SSD 上存放模型的绝对路径。脚本会在其中创建 `int4` 和 `bf16` 子目录 |
| `CUDA_BUILD` | 驱动支持 CUDA 13.0 时使用默认的 `cu130`。若只支持到 CUDA 12.9，填写 `cu129`，安装时还需访问 GitHub Releases 和 PyTorch 下载源 |
| `SERVE_GPUS` | 留空以继承平台分配的 `CUDA_VISIBLE_DEVICES`。只有确认卡号或 UUID 映射后才手动指定 |
| `TP` | 双卡使用 `2`，四卡使用 `4`。部署脚本只接受这两个值 |

### 检查通信，再下载权重

```bash
bash deploy.sh setup
bash deploy.sh probe
```

`setup` 在仓库内创建 `.serve4090` 虚拟环境。`probe` 显示 GPU 拓扑和共享内存，检查前 `TP` 张可见卡的型号、空闲显存，并执行 NCCL BF16 all-reduce。默认配置 `GPU_UTIL=0.90` 要求每张卡至少有 90% 的显存空闲。

看到 `PASS: NCCL all_reduce 2` 后，再执行下面两条命令。这个标志只说明双卡通信测试通过，此时还没有加载模型。

```bash
bash deploy.sh int4
bash deploy.sh smoke
```

`int4` 下载约 30.26 GB 的[官方 GPTQ INT4 权重](https://huggingface.co/Qwen/Qwen3.5-27B-GPTQ-Int4)。若想同时保留约 55.59 GB 的 BF16 原始权重，可将第一条命令换为 `bash deploy.sh download`。两份权重分别保存，下载脚本按固定的模型版本校验文件大小和 LFS 文件的 SHA256。只下载 INT4 的用户可在第 3 节补齐 BF16。

`smoke` 会再次检查通信，启动临时服务，等待健康检查通过，再核对模型名并发送一道加法题。脚本检查回答中是否包含数字 5。双卡部署成功时，终端会输出以下信息，随后脚本关闭临时服务。

```text
PASS: INT4 chat completion on TP=2
```

### 持续运行文本服务

需要持续提供 API 时，在第一个终端执行以下命令，保持终端打开。

```bash
bash deploy.sh serve
```

等服务启动后，在同一节点的第二个终端进入仓库目录，执行 `bash deploy.sh test`。默认 API 地址为 `http://127.0.0.1:8000/v1`，模型名为 `qwen35-27b-int4`。服务只监听本机回环地址，远程访问可使用平台的 SSH 隧道。

vLLM 只加载 `$MODEL_ROOT/int4`，默认并发为 1，输入和输出合计最多 4096 个 token，关闭 CUDA Graph 和自定义 all-reduce。这个接口只处理文本，无法调用后续训练的连续动作头。开始仿真或训练前，在第一个终端按 Ctrl+C 停止服务，释放显存。

### 按失败位置排查

| 现象 | 处理方法 |
| --- | --- |
| `probe` 未通过 | 检查同一节点的可见卡数、空闲显存、驱动和 `/dev/shm`。用 `NCCL_DEBUG=INFO bash deploy.sh probe` 查看通信日志。默认 `NCCL_P2P_DISABLE=1`，确认平台支持 GPU 直连后再尝试设为 0 |
| 权重校验失败 | 根据报错移走损坏文件和对应目录下的 `.verified.json`，重新下载该版本。避免多个作业同时写入同一目录 |
| `smoke` 报端口占用 | 检查是否已有服务运行，必要时修改 `config.local` 中的 `PORT`。测试和隧道转发使用同一端口 |
| 通信通过，但模型未启动 | 打开终端中 `Server log` 指向的 `$MODEL_ROOT/serve-*.log`，查看第一条异常。若加载后显存不足，先停掉占卡进程，再尝试 `MAX_LEN=2048`。仍不足时可申请四张卡并设置 `TP=4` |
| 切换节点后找不到解释器或模型 | 检查共享 SSD 挂载路径和 `config.local`。系统镜像、Python 路径或 CUDA 版本变化时，先将对应虚拟环境目录改名备份，再执行该阶段的安装命令 |

## 2. 在 4090 上检查 Isaac Lab

训练示例使用 `Isaac-Cartpole-v0`，接收一维状态向量并输出归一化连续动作。当前尚未接入 GTAQ 专用任务。若使用相机、字典观测、动作分块或特殊动作缩放，请先阅读第 5 节。

在 4090 节点准备相互兼容的 Isaac Sim 和 Isaac Lab 2.x，并确认能访问场景资产。将 `ISAAC_PYTHON` 填为该环境中能导入 `isaaclab` 的 Python 可执行文件绝对路径。将 `RUN_ROOT` 填为本次实验在共享 SSD 上的新目录，后续 SFT 和 PPO 共用这个目录。

```bash
bash train.sh sim-test
```

看到 `PASS: reset and step` 及观测、动作的形状，说明环境能完成重置和一步仿真。已有示范数据时，可直接进入第 3 节。

如果只想检查数据能否从仿真传到训练阶段，可执行 `bash train.sh fixture`。该命令仅支持默认 Cartpole 任务，会创建 `$RUN_ROOT/fixture.jsonl`，同名文件已存在时会退出。把该文件的绝对路径填入 `SFT_DATA` 即可测试。样本由随机动作生成，不能用于评估策略效果。正式训练时请更换 `RUN_ROOT`，并把 `SFT_DATA` 指向真实示范数据。

## 3. 切换到 H100，训练 LoRA 和动作头

释放 4090 后申请 H100，进入共享 SSD 上的同一仓库。检查 `CUDA_BUILD` 是否适配当前节点，将 `SFT_DATA` 填为 JSONL 文件的绝对路径。每行包含一组观测和动作，`obs` 对应 Isaac Lab 的 `policy` 观测，`action` 的各分量应在 [-1, 1] 内。请确保各维度的排列顺序、单位和归一化方式与仿真环境一致。

```json
{"obs":[0.01,0.0,-0.02,0.04],"action":[0.1]}
```

```bash
bash train.sh setup-h100
bash train.sh bf16
bash train.sh sft
```

`setup-h100` 创建 `.h100` 环境。`bf16` 下载或重新校验原始权重。训练脚本将任务指令和状态向量转为文本，用 Qwen 最后一个位置的隐藏状态预测连续动作，再根据示范动作的均方误差更新注意力层的 LoRA 参数和动作头。默认按 `SFT_EPOCHS=1` 遍历一次数据集，原始 BF16 权重保持不变。

切换节点前，确认 `$RUN_ROOT/sft/` 下已有 `adapter/`、`head.pt` 和 `READY`。保留这个目录和 `$MODEL_ROOT/bf16`，下一阶段会同时读取两者。释放持久盘前请另行备份。

## 4. 在三张 RTX 4090 上执行在线 PPO

释放 H100，申请同一节点的三张 4090，回到共享 SSD 上的仓库。确认 `ISAAC_PYTHON` 在新节点上可用，并检查 `CUDA_BUILD`。沿用 SFT 阶段的 `RUN_ROOT`、`TASK` 和 `INSTRUCTION`。PPO 启动时会核对任务名、指令、观测维度和动作维度，任一项不匹配都会退出。

```bash
bash train.sh setup-4090
bash train.sh sim-test
bash train.sh ppo
```

`setup-4090` 创建独立的 `.ppo4090` 环境。PPO 按 `CUDA_VISIBLE_DEVICES` 的顺序分配设备，前两张卡各加载 32 层，第三张卡在独立进程中运行 Isaac Lab。`SERVE_GPUS` 只影响部署脚本。策略模型在读取 BF16 权重时将冻结基座量化为 NF4，再加载 SFT 保存的 LoRA 和动作头。

默认使用 2 个并行环境（`NUM_ENVS=2`），每个环境采样 8 步（`HORIZON=8`）。脚本默认只采集一批数据（`UPDATES=1`），对每批数据执行 2 轮更新。策略使用经 tanh 变换的高斯分布生成动作，结合环境奖励、MLP 价值网络和广义优势估计（GAE）计算 PPO 裁剪目标。

首次运行后，检查日志中的 `mean reward` 和 `last loss` 是否为有限数值，并核对 `$RUN_ROOT/ppo/` 下的 `adapter/`、`head.pt`、`ppo.pt` 和 `READY`。这些文件用于确认参数已保存。判断策略是否改善还需要单独评估任务表现。

脚本只保存最终参数，不支持恢复优化器状态。若要增大 `HORIZON` 或 `UPDATES` 后重新训练，请先将已有的 `ppo/` 目录改名归档，保留同级的 `sft/`。脚本会从 SFT 结果重新开始，遇到已有的输出目录会退出。

## 5. 接入其他任务

在 SFT 前将 `TASK` 设为已注册的 Gym 任务名，将 `INSTRUCTION` 设为任务指令。若需导入自定义任务注册模块，请在 `TASK_IMPORT` 中填写 Isaac Lab 环境能导入的模块名。

接入新任务时，先在 [sim.py](sim.py) 中检查观测提取、动作缩放和自动重置行为，再核对 [policy.py](policy.py) 的输入编码与动作分布。当前实现把超时和真正终止都当作回合结束。若任务需要在超时时估计后续回报，应保留重置前的最后一次观测，并用它计算价值估计。

更多参数见 [vLLM 服务文档](https://docs.vllm.ai/en/v0.21.0/cli/serve/) 和 [Isaac Lab 任务注册文档](https://isaac-sim.github.io/IsaacLab/v2.2.1/source/tutorials/03_envs/register_rl_env_gym.html)。

## 无头桌面任务与独立 PPO 基线

在启智 Linux 实例中使用单独的 Python 3.11 环境。配置参考 [Isaac Lab 2.3.2 安装说明](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/isaaclab_pip_installation.html)。脚本默认关闭窗口和摄像头。默认继承调度器的可见 GPU，首次启动需要能访问 NVIDIA Franka 资产，或指定包括依赖资源的本地 PANDA_USD 路径。首次运行 Isaac Sim 前请阅读 NVIDIA 许可并按平台要求操作。

| 名称 | 目标 | 成功标准 |
| --- | --- | --- |
| brush | 固定圆柱刷具扫过盘面，对应 TACO 的滚刷清洁盘子 | 根据工具与盘面的几何距离判定，25 个采样点累计覆盖至少 20 个 |
| door | 拉开铰链柜门后关回 | 先达到 60°，再回到 5° 以内，角速度低于 0.15 rad/s |
| tidy | 将桌面两只瓶子放入同一收纳盒并移开手 | 两只瓶子的中心均在盒内指定范围，速度和角速度低于阈值，手距两瓶均超过 12 cm |

成功条件连续满足 15 个控制步后结束。刷具覆盖是累计值。门和收纳按完整任务留出，可能与原视频共享抓取等子动作。三个任务共享 72 维状态和 8 维动作，分别控制七个关节增量和夹爪开度。

默认 TABLE_HOME 为仓库旁的 isaac 目录。将私有尺寸文件放在其 assets/rich.json 中。front 是柜面宽、高、厚，handle 是把手长、伸出距离、厚度，单位为米。levels 按瓶身从底到顶给出各层半径、高度，生成时统一缩放至瓶底直径 40 mm。参数取自 Rich Knowledge 的 StorageFurniture 和 Bottle。柜面改为铰接安装，盘、盒与刷具为程序生成的简化几何。请勿提交私有尺寸和生成资产。

```bash
bash table.sh setup
bash table.sh assets
NUM_ENVS=4 bash table.sh check all
STEPS=131072 bash table.sh train brush
```

自检逐个启动无头应用，检查 reset、32 步零动作、有限值、维度和再次 reset。每项应输出 PASS。默认虚拟环境 /tmp/gtaq-lab 随实例回收，可用 LAB_VENV 指向持久目录。已有环境可设置 ISAAC_PYTHON。

训练使用 Stable-Baselines3 的 MLP 策略，独立于视频 SFT。加载训练输出的 policy.zip 进行冻结评估，先记录两个留出任务的成功率，再分别从同一原始策略继续训练。续训会生成新目录。该基线无法验证 Qwen 时序 LoRA 的迁移收益，后者仍需视觉观测与动作策略适配。

```bash
export CHECKPOINT=/absolute/path/to/brush/policy.zip
for task in brush door tidy; do EPISODES=100 bash table.sh eval "$task"; done
for task in door tidy; do bash table.sh train "$task"; done
```
