# 启智运行手册 · 时序 SFT V2 与 Franka 测评

## 1. 复用现有机器

以下命令在同一个 Bash 会话运行。进入已有代码目录，确认工作区没有待保留的改动，再更新分支。若拉取失败，先核对当前分支和本地改动。保留原来的 config.local、权重和虚拟环境。

```bash
git status -sb
git switch cluster/4090-ppo-h100-sft
git pull --ff-only origin cluster/4090-ppo-h100-sft
nvidia-smi
df -h .
command -v ffmpeg
test -f config.local || cp config.example config.local
```

检查 config.local。MODEL_ROOT 指向含 int4/.verified.json 的父目录，TEMPORAL_ROOT 直接包含 index、Experiments、TACO、ARCTIC，RUN_ROOT 填持久盘上的绝对输出路径。v2.sh 会用 V2_ROOT 覆盖 RUN_ROOT。训练和推理使用调度器分配的首张可见 GPU，建议沿用 48 GB 环境，避免与仿真或推理服务抢显存。

新实例缺环境时运行 `bash train.sh setup-int4`。缺权重时先执行 `set -a; source ./config.local; set +a` 再运行 `.sft-int4/bin/python weights.py int4`。这一步涉及模型下载或完整校验。已具备环境与权重可跳过。

```bash
export RUNS="$(realpath ../runs)"
export OLD="$RUNS/temporal-1218/temporal/step-002212"
export EXP="$RUNS/v2-$(date +%Y%m%d-%H%M%S)"
export V2_ROOT="$EXP/baseline"
test -s "$OLD/READY" && test -s "$OLD/head.pt" && test -d "$OLD/adapter"
bash v2.sh check
```

若历史输出存放在别处，调整 RUNS 和 OLD。记下 EXP，重连后恢复同一路径。check 会核验冻结数据量、轨迹、人工参考、采样与指标，解码两个片段并检查权重文件。每个阶段确认退出码为 0 后继续。不要同时启动两个训练任务。

## 2. 快速验证与训练

```bash
export V2_ROOT="$EXP/model"
export SFT_INIT="$OLD"
export MOTION_WEIGHT=0.1 SEMANTIC_WEIGHT=0
bash v2.sh smoke
tail "$V2_ROOT/smoke/temporal/train.jsonl"
```

smoke 独立执行 8 步，确认 T、A 均有 motion 项、损失有限且生成 step-000008/READY。正式训练重新从 OLD 加载 adapter 和 head.pt，初始化新优化器。要从基座开始可 unset SFT_INIT。长作业建议在平台持久任务或 tmux 中运行，日志在 V2_ROOT 下。

```bash
bash v2.sh train
tail "$V2_ROOT/train.log"
export NEW="$V2_ROOT/temporal/step-002610"
test -s "$NEW/READY"
```

默认一轮 2610 步。步数随配置变化，以日志最后一次 Checkpoint 为准。第 1 步、每 250 步及最后一步保存。中断后用完整的 V2 检查点恢复，保持所有监督与采样配置一致，使用新目录。下例假设已完成 1000 步。

```bash
export SFT_RESUME="$EXP/model/temporal/step-001000"
export V2_ROOT="$EXP/resumed"
bash v2.sh resume
export NEW="$V2_ROOT/temporal/step-002610"
```

SFT_EPOCHS 和 MAX_STEPS 是累计上限。续训跑完第一轮后继续第二轮需设 SFT_EPOCHS=2。READY 最后写入。training.pt 包含辅助头、优化器、CPU/CUDA 随机状态。恢复按步号重建采样顺序。不保证跨驱动逐位一致。SFT_INIT 只加载时序头和 LoRA。

| 参数 | 推荐起点 | 说明 |
|---|---|---|
| SAMPLING | balanced | 按原序列循环，每次随机取一个视角。ARCTIC_SHARE 默认 0.25。sequence 每序列一次，record 每视频一次 |
| ZERO_WEIGHT | 0.25 | 自动零检出样本的时序损失系数。0 排除，1 全权重 |
| MASK_OPEN | 1 | 截断端附近 12 原帧屏蔽对应边界通道，保留邻近有效峰 |
| BOUNDARY_WEIGHT | 4 | 起止通道 BCE 正权重 |
| MOTION_WEIGHT | 0.1 | v2.sh 默认打开，直接 train.sh 默认关闭。TACO 工具在目标坐标系的位移模长，ARCTIC 为关节变化绝对值，跳过两段 pilot。按序列非零变化中位数缩放后取 log1p，分别用 Smooth L1 |
| SEMANTIC_WEIGHT | 0 | 可试 0.02，TACO 134 类三元组辅助交叉熵。未见类验证集不报告闭集准确率 |
| SFT_SEED / SAVE_EVERY | 42 / 250 | 随机种子和存盘周期 |

上述参数是实验起点。TACO 几何监督启用前应抽查视频时间零点和工具相对运动。可先用 MOTION_WEIGHT=0 做时序对照。单次一个变长窗口，时间维没有补帧。对比方案时固定初始化和更新预算，另建输出目录。旧策略近似对照可设 SAMPLING=record MASK_OPEN=0 ZERO_WEIGHT=1 MOTION_WEIGHT=0 SEMANTIC_WEIGHT=0，随机窗口顺序与历史实现有差异。

## 3. 对比旧模型与新模型

以下两次评估分别使用独立输出目录。可先在训练前单跑旧模型。仅对自动 val 的 203 + 29 条记录调参，再冻结解码器评估人工集。不要根据人工结果反复调整训练。

```bash
evaluate_one() {
  export V2_ROOT="$EXP/$1" SFT_CHECKPOINT="$2"
  bash v2.sh val && bash v2.sh human
}
evaluate_one baseline "$OLD" && evaluate_one candidate "$NEW"
cat "$EXP"/{baseline,candidate}/human/eval/metrics.json
```

val/eval/metrics.json 是初始解码结果，grid.json 第一项是选定配置。共享阈值、最短时长和边界峰值修正半径按两域 active、IoU≥0.5 区间、起止 ±5 帧四项 F1 的宏平均选择。每段按冻结步长解码，16 帧滑窗、8 帧移动，重叠概率平均后线性插回原帧。半径 0 只使用 active 过阈值区间。区间及边界按相似度贪心一对一匹配，组内累加计数计算 F1。无分母时记 null。

human/eval/metrics.json 分 T100、fixed、A01 正式和练习。TACO 帧级评估用人工范围中点向下取整，边界评估保留范围。A01 闭端点加一。_auto 代表自动标注对人工的结果，_always 和 _never 是常数基线。predictions.jsonl 存逐段概率、预测和参考。两视角来自同一批序列。8 条正式 A01 需同时看逐段结果。

## 4. 仿真和离线视觉测评

使用独立 Isaac Lab 环境。若环境已回收且已按平台要求处理 NVIDIA 许可，可用 bash table.sh setup 重建。已有 USD 时直接复用。缺资产时需先放置私有 assets/rich.json，再执行 bash table.sh assets。离线机器需要可访问的 Franka 资源，可设置 PANDA_USD。检查表格任务前先确认可用 GPU 和资产。

```bash
export TABLE_HOME="$(realpath ../isaac)"
export ISAAC_PYTHON=/tmp/gtaq-lab/bin/python
export NUM_ENVS=4
bash table.sh check all
export BENCH_DIR="$EXP/scripts"
SEEDS="42 43 44" RECORD_RGB=1 RGB_STRIDE=4 bash benchmark.sh
cat "$BENCH_DIR/benchmark.csv"
```

每个种子、任务和环境各一回合。benchmark.csv 给出胜率、失败、超时、平均回报与步数。各 seed 目录保留动作和进度。进度为刷盘覆盖率、柜门角度或入盒数量。若渲染不可用，可换 BENCH_DIR 并设 RECORD_RGB=0，仅评估控制。首次可用 NUM_ENVS=1 SEEDS=42 在另一目录试跑。录制依赖支持 RTX 渲染的 Isaac 环境。

```bash
export TRIAL_DIR="$BENCH_DIR"
V2_ROOT="$EXP/replay-old" SFT_CHECKPOINT="$OLD" bash v2.sh replay
V2_ROOT="$EXP/replay-new" SFT_CHECKPOINT="$NEW" bash v2.sh replay
```

replay/replay.json 保存每个回合的采样步、三通道概率、成功标记和 active 与绝对进度变化的相关系数。跳过初始帧，常数或不足两对有效值时为 null。该结果仅供域迁移诊断。相机时间与物理步仍需在启智抽查。时序头不产生 8 维动作，脚本胜率不代表 Qwen 控制效果。

已有独立 SB3 策略时可用 `CHECKPOINT=/absolute/path/policy.zip EPISODES=100 SEED=42 bash table.sh eval brush`，分别替换 door、tidy。仅加载自己信任的策略文件。每个环境按配额统计已结束回合，结果在 TABLE_HOME/runs/任务/eval_*/。不使用时序 LoRA 作为 PPO 权重。
