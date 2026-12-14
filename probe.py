"""One-node Ada checks. Exit before loading any model on failure."""
import datetime
import os
import sys
import torch
import torch.distributed as dist

n = int(os.environ["TP"])
if "--nccl" not in sys.argv:
    if torch.cuda.device_count() < n:
        raise SystemExit(f"Need {n} visible GPUs in ONE node")
    print("Torch", torch.__version__, "CUDA", torch.version.cuda)
    for i in range(n):
        free, total = torch.cuda.mem_get_info(i)
        print(i, torch.cuda.get_device_name(i), "free GiB", round(free / 2**30, 2))
        if "4090" not in torch.cuda.get_device_name(i) or free < total * float(os.getenv("GPU_UTIL", ".90")):
            raise SystemExit(f"GPU {i}: expected free RTX 4090, check allocation")
else:
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=90))
    try:
        x = torch.ones(1024 * 1024, device=f"cuda:{rank}", dtype=torch.bfloat16)
        dist.all_reduce(x)
        if not (x == n).all().item():
            raise SystemExit("Bad NCCL reduction")
        if rank == 0:
            print("PASS: NCCL all_reduce", n)
    finally:
        dist.destroy_process_group()
