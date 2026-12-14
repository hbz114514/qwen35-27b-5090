# 在单张 RTX 5090 上部署 Qwen3.5-27B

仅在远端 Linux 实例执行。仓库只存代码和说明。选用官方后训练模型，训练留档对应同一系列的未量化版本。若要从预训练 Base 继续训练，需另选 Base 权重。

| 持久盘子目录 | 官方来源 | 文件总量 | 用途 |
| --- | --- | ---: | --- |
| bf16 | [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) | 55.59 GB | 后续训练，本次只下载和校验 |
| int4 | [Qwen3.5-27B-GPTQ-Int4](https://huggingface.co/Qwen/Qwen3.5-27B-GPTQ-Int4) | 30.26 GB | 在线文本推理 |

两份快照的提交号固定在 weights.py。官方 GPTQ 只量化部分模块，注意力等模块仍使用原有精度。推理进程只加载 int4 目录，CPU 卸载也只涉及该目录中的参数。

## 1. 选择实例

选 x86_64 Ubuntu，独占 RTX 5090 32 GB，建议 64 GB 或更多系统内存。使用支持 CUDA 13.0 的 NVIDIA 驱动和带 Python 3.11、venv、Git、编译工具的镜像。建议持久盘空闲至少 120 GB，系统盘另留 35 GB 安装环境和缓存。确认能访问 GitHub、PyPI 和 Hugging Face 及其文件下载服务。下列 /data 请换成平台实际挂载的持久盘，确认销毁实例后仍保留。

```bash
nvidia-smi
python3.11 --version
df -h /data /tmp
cd /data
git clone https://github.com/hbz114514/qwen35-27b-5090.git
cd qwen35-27b-5090
export MODEL_ROOT=/data/qwen35-models
bash deploy.sh setup
bash deploy.sh download
```

私库克隆可用只授予该仓库 Contents 读取权限的 GitHub token，在 Git 提示密码时输入，避免写进命令或日志。已有授权 SSH 密钥也可用 git@github.com:hbz114514/qwen35-27b-5090.git。

setup 创建独立 .venv，检查 CUDA 并保存实际依赖清单。download 先存 BF16 再存 INT4。每份按官方清单核对大小及 LFS 文件 SHA256，成功后写入各自的 .verified.json。中断后重跑 download 可复用已下载文件。若校验失败，按报错将损坏文件移出目录，同时移走该目录下的 .verified.json，再重试。请将 bf16 同步到独立备份存储后再释放持久盘。训练时读取 bf16，将训练输出放在新目录。

## 2. 启动和验收

在上述终端前台启动。长时间运行可在 tmux 会话中操作，或将以下命令设为平台启动命令。

```bash
cd /data/qwen35-27b-5090
export MODEL_ROOT=/data/qwen35-models
bash deploy.sh serve
```

等待 vLLM 报告 Application startup complete。在远端第二个终端执行

```bash
cd /data/qwen35-27b-5090
bash deploy.sh test
nvidia-smi
```

测试查询模型列表并请求一次对话，预期输出 5 和 token 统计。API 地址为 http://127.0.0.1:8000/v1，模型名 qwen35-27b-int4。Ctrl+C 停止前台服务。重启实例后重新设置 MODEL_ROOT 并执行 serve 即可，若环境已丢失则先执行 setup。

默认只监听回环地址，无 API 密钥，适合单用户独占实例。远程访问时，在客户端另开终端建立隧道，将大写占位符换成平台 SSH 连接信息，保持连接后使用同一 API 地址。客户端只转发请求。

```bash
ssh -N -L 8000:127.0.0.1:8000 -p SSH_PORT USER@HOST
```

## 3. 显存与速度

默认纯文本、并发 1、输入和输出合计最多 8192 token，禁用 CUDA Graph，使用 90% 显存预算，最多卸载 6 GiB INT4 快照参数至 CPU。PCIe 传输会降低速度。以下是调试起点，尚未在实卡测试。每次调整前先停止旧服务。

- 启动报显存不足时，先检查其他进程和实际显存，再尝试 `CPU_GB=10 MAX_LEN=4096 bash deploy.sh serve`。
- 独占 32 GB 且有余量时，可尝试 `CPU_GB=2 GPU_UTIL=0.95 MAX_LEN=4096 bash deploy.sh serve`，再逐步尝试 CPU_GB=0，观察启动日志中的 KV cache 容量并重新测试。
- 端口被占用时，serve 和 test 两端都设置相同的 PORT，并同步修改 SSH 转发端口。
- 下载出现网络超时时，检查平台出网和代理。驱动不兼容时换用支持 CUDA 13.0 的远端实例镜像及宿主驱动。

参考 [vLLM 0.21.0 参数](https://docs.vllm.ai/en/v0.21.0/cli/serve/) 和 [官方量化配置](https://huggingface.co/Qwen/Qwen3.5-27B-GPTQ-Int4/blob/main/config.json)。
