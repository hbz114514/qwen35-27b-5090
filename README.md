# 启智平台 · 4090 部署与 Isaac Lab PPO，H100 SFT

分支 `cluster/4090-ppo-h100-sft`。原 5090 版留在 main。所有命令只在云端 Linux x86_64 执行。按同一节点多卡设计，无跨节点通信配置。平台调度器负责分配 GPU，每个阶段只启动一个作业进程。以下是待实卡验收的起始配置。

| 作业 | 建议申请 | 成功标志 |
| --- | --- | --- |
| GPTQ INT4 文本服务 | 同节点 2 × 4090 24 GB，必要时 4 张 | smoke 输出 PASS 且临时服务退出 |
| 动作监督微调 | 1 × H100 80 GB | RUN_ROOT/sft/READY |
| 在线 PPO | 同节点 3 × 4090，前两张分层加载策略，第三张运行 Isaac Lab | 打印 reward、loss，生成 RUN_ROOT/ppo/READY |

## 1. 先验收 4090 部署

选 Ubuntu 22.04/24.04、Python 3.11 和 venv、Git、curl、编译工具、建议 96 GB 以上主存、容器共享内存建议 8 GiB 起。共享 SSD 建议预留 200 GB 以上，另计 Isaac Lab 资产和训练数据。确保能访问 GitHub、PyPI、Hugging Face 文件服务。私库使用已授权的 Git 凭证，勿把密钥写入仓库。

在共享 SSD 上运行以下命令，后续回到同一工作目录。

```bash
git clone -b cluster/4090-ppo-h100-sft https://github.com/hbz114514/qwen35-27b-5090.git qwen35-4090
cd qwen35-4090
cp -n config.example config.local
nvidia-smi
nano config.local
```

首次只填 MODEL_ROOT，使用共享 SSD 的绝对路径。config.local 属于 Bash 配置，等号两侧不要留空格。检查驱动支持的 CUDA 上限，默认 CUDA_BUILD=cu130，需要 CUDA 13.0 兼容驱动。支持 12.9 的节点可选 cu129，使用 vLLM 官方 GitHub wheel 和 PyTorch cu129 源。切换版本时使用新的虚拟环境目录或新克隆。SFT 和 PPO 可按各自节点的驱动分别安装。ISAAC_PYTHON 使用平台单独的 Isaac Lab 环境。

```bash
bash deploy.sh setup
bash deploy.sh probe
bash deploy.sh int4
bash deploy.sh smoke
```

- probe 检查调度器分配的前 TP 张可见卡、空闲显存、拓扑及 NCCL BF16 all-reduce。SERVE_GPUS 留空即可，避免覆盖平台提供的 CUDA_VISIBLE_DEVICES。仅在已确认映射时手填卡号或 UUID。
- int4 只下载官方 Qwen3.5-27B-GPTQ-Int4，约 30.26 GB。download 同时下载 BF16 和 INT4。两份快照固定提交并检查文件大小和 LFS SHA256。若先只下载 INT4，在第 3 步补齐 BF16，约 55.59 GB。保留整个 MODEL_ROOT/bf16，释放持久盘之前另做备份。
- smoke 自动启动临时服务，等待健康检查，检查模型名并请求 2+3，回答含 5 才通过。结束后停止临时服务。日志位于 MODEL_ROOT/serve-*.log。下载和环境安装不会自动启动推理。

长期服务前台运行，第二个终端验证。Ctrl+C 关闭。只监听 127.0.0.1，适用于独占节点，可通过平台 SSH 隧道访问。

```bash
bash deploy.sh serve
# 第二个终端在相同目录运行
bash deploy.sh test
```

OpenAI API 地址为 http://127.0.0.1:8000/v1，模型名 qwen35-27b-int4。默认纯文本、并发 1、上下文 4096，关闭 CUDA Graph 和自定义 all-reduce。只加载 int4 目录。该服务用于验证官方量化模型部署，不能直接调用 SFT/PPO 连续动作头。PPO 自行采样，运行前停止 vLLM，避免重复占卡。

### 4090 排障顺序

1. probe 不通过时先核实同节点卡数、空闲显存、容器共享内存与驱动。脚本默认 NCCL_P2P_DISABLE=1。运行 `NCCL_DEBUG=INFO bash deploy.sh probe` 获取诊断。平台确认支持直连后才尝试设置为 0。
2. 端口已占用时修改 config.local 的 PORT。加载失败时查看日志里的第一条异常。显存紧张先排除旧服务，再把 MAX_LEN 降至 2048，仍不足时申请四张卡并设 TP=4。不要用 TP=3。
3. 快照校验失败，移走损坏文件及该快照的 .verified.json 后重新下载。保留另一份权重。不要在多个作业中并发写同一个快照。
4. 切换节点后检查共享 SSD 挂载位置。若 Python 解释器路径或系统镜像变化，重建相应虚拟环境。不要把本地 Windows 路径写入配置。

## 2. 先单独验证 Isaac Lab

在 4090 节点使用已安装匹配版本的 Isaac Sim 和 Isaac Lab 2.x 环境，确认允许访问场景资产。填写 ISAAC_PYTHON 为能导入 isaaclab 的 Python 可执行文件绝对路径，RUN_ROOT 为本次实验的共享 SSD 新目录。默认 Cartpole 不需要相机。

```bash
bash train.sh sim-test
# 可选，生成随机动作样本，只检查跨阶段数据通路
bash train.sh fixture
```

sim-test 要输出 PASS、观测和动作形状。fixture 只支持默认任务，独占创建 RUN_ROOT/fixture.jsonl。测试时将 SFT_DATA 填成该文件的绝对路径。随机动作没有示范价值。正式训练换新 RUN_ROOT 和真实数据。

## 3. 切换至 H100，做连续动作监督微调

释放 4090 后重新申请 H100，进入共享 SSD 上的仓库。填写 SFT_DATA 为 JSONL 绝对路径。每行一组浮点向量，obs 是 Isaac Lab 返回的 policy 观测，action 已按环境要求归一化至 [-1,1]。以下仅展示格式。

```json
{"obs":[0.01,0.0,-0.02,0.04],"action":[0.1]}
```

```bash
bash train.sh setup-h100
bash train.sh bf16
bash train.sh sft
```

这里的 SFT 是行为克隆。任务指令和数值状态转为文本，取 Qwen 最后一个隐藏状态，通过动作头预测连续动作，以 MSE 更新注意力 LoRA 和动作头。BF16 原始基座只读。保存 sft/adapter、head.pt 和 READY，无需复制整套权重。数据顺序、单位、归一化和指令必须与仿真一致。

## 4. 释放 H100，申请同节点三张 4090

```bash
bash train.sh setup-4090
bash train.sh sim-test
bash train.sh ppo
```

PPO 从原始文件加载时将冻结的语言基座量化为 NF4，恢复 H100 保存的 LoRA 和动作头。不会启动 BF16 推理服务，也不使用 GPTQ 服务采样。前两张卡按各 32 层切分，第三张通过独立 Python 进程执行 Isaac Lab。PPO 使用 tanh 高斯动作、环境奖励、MLP Critic、GAE 和裁剪目标。默认 2 个并行环境、8 步、1 轮采样、2 轮更新。先检查有限的 loss 和落盘文件，再增大 HORIZON 和 UPDATES。

输出在 RUN_ROOT/ppo 下，包含适配器、动作头、Critic、log_std 和 READY。不会覆盖已有输出。当前仅保存最终参数，无优化器断点恢复。简化实现把超时和终止都作为回合边界，长时任务应根据真实终止观测调整 bootstrap。

## 5. 接入其他任务

- TASK 填注册的 Gym 任务名。TASK_IMPORT 可填 Isaac 环境中可导入的注册模块。INSTRUCTION 填任务指令，SFT 和 PPO 保持一致。
- 当前仅支持批量扁平 policy 状态及归一化连续动作，按 Isaac Lab 自动重置约定处理。相机、多模态、字典观测、动作分块或特殊动作缩放需要适配 sim.py 和 policy.py。尚未接入专用 GTAQ 任务。
- [vLLM 参数](https://docs.vllm.ai/en/v0.21.0/cli/serve/) · [Isaac Lab 任务注册](https://isaac-sim.github.io/IsaacLab/v2.2.1/source/tutorials/03_envs/register_rl_env_gym.html) · [官方 INT4 模型](https://huggingface.co/Qwen/Qwen3.5-27B-GPTQ-Int4)
