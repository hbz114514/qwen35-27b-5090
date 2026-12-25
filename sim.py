"""Run in the Isaac Lab environment, isolated from transformers."""
import importlib
import json
import os
import socket
import sys
from isaaclab.app import AppLauncher

args = sys.argv[1:]
sys.argv = sys.argv[:1]
launcher = AppLauncher(headless=True, device="cuda:0", enable_cameras=os.getenv("RECORD_RGB")=="1")
app = launcher.app
try:
    import torch
    import gymnasium as gym
    import isaaclab_tasks
    from isaaclab_tasks.utils import parse_env_cfg

    if os.getenv("TASK_IMPORT"):
        importlib.import_module(os.environ["TASK_IMPORT"])
    task = os.environ["TASK"]
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=int(os.environ["NUM_ENVS"]))
    if args == ["trial"]:
        cfg.seed = int(os.getenv("SEED", "42"))
    env = gym.make(task, cfg=cfg)
    try:
        with torch.inference_mode():
            obs, _ = env.reset()
            shape = env.unwrapped.action_space.shape
            if obs["policy"].ndim != 2 or len(shape) != 2:
                raise ValueError("Expected flat vector observations and continuous actions")
            if args == ["trial"]:
                from trial import run
                run(env, obs["policy"], cfg.seed)
            elif args == ["fixture"]:
                path = os.path.join(os.environ["RUN_ROOT"], "fixture.jsonl")
                with open(path, "x", encoding="utf-8") as file:
                    for _ in range(4):
                        action = torch.rand(shape, device="cuda:0") * 2 - 1
                        for state, a in zip(obs["policy"].tolist(), action.tolist()):
                            print(json.dumps({"obs": state, "action": a}), file=file)
                        obs, *_ = env.step(action)
                print("Random smoke fixture only:", path, flush=True)
            elif not args:
                for _ in range(32):
                    obs, reward, _, _, _ = env.step(torch.zeros(shape, device="cuda:0"))
                    if not torch.isfinite(obs["policy"]).all() or not torch.isfinite(reward).all():
                        raise FloatingPointError("Invalid observation or reward")
                if task.startswith("GTAQ-"):
                    assert obs["policy"].shape == (shape[0], 72) and shape[-1] == 8
                env.reset()
                print("PASS: reset and step", task, obs["policy"].shape, shape, flush=True)
            else:
                sock = socket.socket(fileno=int(args[0]))
                stream = sock.makefile("rb")

                def send(obj):
                    sock.sendall((json.dumps(obj, allow_nan=False) + "\n").encode())

                send([obs["policy"].tolist(), shape[-1]])
                for line in stream:
                    action = torch.tensor(json.loads(line), device="cuda:0", dtype=torch.float32)
                    if tuple(action.shape) != tuple(shape):
                        raise ValueError("Invalid action batch")
                    obs, reward, terminated, truncated, _ = env.step(action)
                    send([obs["policy"].tolist(), reward.tolist(),
                          (terminated | truncated).tolist()])
    finally:
        env.close()
finally:
    app.close()
