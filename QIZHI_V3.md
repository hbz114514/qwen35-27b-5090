# 启智 V3 · Affordance、时序、真机评分与仿真

## 更新和预检

在旧的 qwen35-4090 目录打开 Bash。先检查有没有未保存的修改。项目和数据放在持久盘，复用旧 config.local、.sft-int4 和模型目录。新机器环境准备见 [V2 手册](QIZHI_V2.md)。TEMPORAL_ROOT 需指向内层完整归档，含 TACO/auto/calibration、ARCTIC/pose/data、Real4 和 Experiments/physical_QA。请在同一会话运行以下命令。

```bash
git status -sb
git switch cluster/4090-ppo-h100-sft
git pull --ff-only origin cluster/4090-ppo-h100-sft
git log -1 --oneline
nvidia-smi
df -h .
command -v ffmpeg
export RUNS="$(realpath ../runs)"
export V3_ROOT="$RUNS/v3-$(date +%Y%m%d-%H%M%S)"
export SFT_INIT="$RUNS/temporal-1218/temporal/step-002212"
echo "$V3_ROOT"
test -s "$SFT_INIT/READY" && test -s "$SFT_INIT/head.pt"
bash v3.sh check
```

记录 V3_ROOT。预检覆盖冻结划分、全部训练和验证序列的辅助标签、样例解码、随机小张量梯度、仿真 trace 结构及输出格式。默认使用调度器分配的首张可见卡，建议沿用 48 GB 设备，先确认显存空闲。若旧检查点在其他目录，调整 SFT_INIT。可 unset SFT_INIT 从基座开始。只加载可信检查点。

## 八步试跑、正式训练和恢复

```bash
bash v3.sh smoke
tail -8 "$V3_ROOT/smoke/temporal/train.jsonl"
```

看到 PASS V3 后，在持久终端或平台训练作业执行以下命令。smoke 产物留在独立目录。默认从旧 adapter 与 head.pt 初始化，新建辅助头、优化器。不要同时在同一卡运行仿真。

```bash
bash v3.sh train
```

另开终端可用 `tail -f "$V3_ROOT/train.log"`，先恢复相同的 V3_ROOT。默认每轮 2610 条时序采样、67 轮 Real4、73 条物理变化分类，共 2750 步。若自定义采样或训练轮数，以最后一个完整检查点为准。正式输出含 adapter、head.pt、interaction.pt、training.pt、READY。每 250 步保存一次，另存第 1 步和最后一步。

仅在中断恢复时使用以下示例，替换步号。保持训练配置一致，写入新目录，SFT_EPOCHS 和 MAX_STEPS 是累计上限。旧版检查点没有匹配的新头，只可初始化。

```bash
export SFT_RESUME="$V3_ROOT/temporal/step-001000"
export V3_ROOT="$V3_ROOT-resumed"
bash v3.sh resume
```

## 测评

```bash
export SFT_CHECKPOINT="$V3_ROOT/temporal/step-002750"
test -s "$SFT_CHECKPOINT/READY"
bash v3.sh affordance
bash v3.sh val && bash v3.sh human
cat "$V3_ROOT/affordance/metrics.json"
cat "$V3_ROOT/human/eval/metrics.json"
```

- affordance 每段时序验证视频取中间至多 16 帧。每个指标按有效视频或回合平均，带样本数。per_clip.jsonl 含工具、目标、动作及候选操作前 3 名、两通道 8×8 热图、归一化中心和下一采样步位移。对照 centre_px 和 constant_centre_px，检查模型是否优于固定图像中心。位置和旋转误差分别用米和度，方向余弦越大越好。使用 EVAL_LIMIT=1 可先在另一 V3_ROOT 快测。
- val 在自动验证集全片滑窗预测、选择解码器，human 复用该配置测 T100、fixed 和 A01。比较旧模型时换新输出目录，设置旧 SFT_CHECKPOINT 后仅运行 val 和 human。人工集不参与调参。
- trace 独立使用历史仿真数据，无需模型。四折留一回合岭回归从 q、dq、原始动作、夹爪宽度、相对抓取位姿预测下一步接触、抓取、进度和 TCP 位移。输出 trace/trace.json。四条轨迹只用于诊断。前七维动作等于下步关节参考，不能按现有 Franka 归一化增量直接重放。

## 无头仿真与录像回放

独立 Isaac 环境和资产准备见 [V2 手册](QIZHI_V2.md)。确认 ISAAC_PYTHON 可用，若实例重建需按当前持久环境修改。录制需支持 RTX 渲染。首次用一组一环境试跑。

```bash
bash v3.sh trace
export TABLE_HOME="$(realpath ../isaac)"
export ISAAC_PYTHON=/tmp/gtaq-lab/bin/python
export NUM_ENVS=1
bash table.sh check all
export BENCH_DIR="$V3_ROOT/camera-test"
SEEDS=42 RECORD_RGB=1 bash benchmark.sh
TRIAL_DIR="$BENCH_DIR" V3_ROOT="$V3_ROOT/camera-test-score" bash v3.sh replay
```

检查 camera-test-score/replay/proxy_*.png 和 affordance/fixed_*.png。每张包含首、中、尾三帧，圆圈是投影参考，十字是模型预测，红色代表工具或 TCP，青色代表目标或任务点。仅在本地实验目录保存，避免公开分享原始画面。检查 camera-test-score/replay/replay.json 中 metrics 覆盖三项任务，核对相机可见性和投影。每个记录的 proxy_uv 中 -1 表示不可见。使用旧录像时没有参考点，仍可输出预测。确认无误后运行完整 36 回合。

```bash
export NUM_ENVS=4 BENCH_DIR="$V3_ROOT/bench"
SEEDS="42 43 44" RECORD_RGB=1 RGB_STRIDE=4 bash benchmark.sh
cat "$BENCH_DIR/benchmark.csv"
TRIAL_DIR="$BENCH_DIR" bash v3.sh replay
```

benchmark.csv 为脚本控制成功率。replay/replay.json 使用同一时刻相机内外参投影 TCP 和任务参考点（盘心、门把手、最近瓶子），报告模型和固定中心的像素距离及 32 像素内比例。工具中心对应 TCP、目标中心对应任务点属于跨域近似。相机延迟和遮挡仍需人工抽查。独立 PPO 评估沿用 table.sh eval。时序模型没有控制机械臂。

## 监督定义与适用范围

- TACO 在训练集建立 15 类动作、17 类工具、9 类目标、134 个组合。functions 用训练集中各工具出现过的动作构造均匀软分布，表示经验性操作先验。与实际动作识别分开报告。验证集未见组合不计闭集三元组准确率。
- 相对位姿为目标坐标系的工具位置和旋转前两列。下一步位移和距离变化由当前及以前的视觉上下文预测。采样步长沿用清单。固定机位 21218078 使用标定文件的 R @ X + T，归档 T_cw 为反向矩阵。归一化到 256 方形补边输入，忽略镜头畸变。热图是物体中心弱监督，第一视角跳过。没有网格表面接触真值。
- ARCTIC 仅对映射匹配的 107 个训练片段和 29 个验证片段读取双手 rot、pose、trans 原始参数和关节轨迹。用 pickletools 检查已知布局，直接取数值字节，不执行 pickle。没有使用 MANO 网格、手指关节 XYZ 或逐像素抓取真值。
- Real4 前视和腕视各均匀取 8 帧并交错输入，任务和步骤选择对应档位头。67/17 按 session 隔离，缺标步骤跳过。total_mae 与满分判别仅统计完整评分。双路帧数及视频时长匹配不能证明硬件同步。
- 物理 QA 使用 evidence 的 8 张有序图和 5 类变化答案，属于视觉分类。按时序原序列重划分，含原 QA 验证集转入的训练样本。新验证仅 7 条 TACO，另做逆序检查。不能与旧 QA 划分的成绩直接比较。
- T/A 损失为原时序 BCE 加运动量损失（MOTION_WEIGHT 默认 0.1）和有效新任务损失均值（INTERACTION_WEIGHT 默认 0.2）。R/Q 各自执行独立更新。旧 SEMANTIC_WEIGHT 保持 0 避免重复分类。权重是实验起点。没有把缺少来源的 Rich Knowledge 操作标签或机器人动作伪装成视觉 GT。
