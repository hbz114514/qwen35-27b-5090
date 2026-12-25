"""State-only PPO baseline, independent of the video SFT checkpoints."""
import os
import sys
from pathlib import Path
from isaaclab.app import AppLauncher

mode = sys.argv.pop()
launcher = AppLauncher(headless=True, device="cuda:0")
app = launcher.app
try:
    import gymnasium as gym
    import torch
    from stable_baselines3 import PPO
    import isaaclab_tasks
    from isaaclab_tasks.utils import parse_env_cfg
    from isaaclab_rl.sb3 import Sb3VecEnvWrapper
    import tabletop

    task = os.environ["TASK"]
    count = int(os.environ["NUM_ENVS"])
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=count)
    cfg.seed = int(os.getenv("SEED", "42"))
    env = gym.make(task, cfg=cfg)
    try:
        checkpoint = os.getenv("CHECKPOINT")
        if mode == "train":
            import time
            out = Path(os.environ["TABLE_OUT"]) / str(time.time_ns())
            out.mkdir(parents=True)
            vec = Sb3VecEnvWrapper(env)
            if checkpoint:
                model = PPO.load(checkpoint, env=vec, device="cuda:0")
            else:
                model = PPO("MlpPolicy", vec, n_steps=128, batch_size=64, verbose=1,
                            seed=cfg.seed, device="cuda:0")
            model.learn(total_timesteps=int(os.getenv("STEPS", "131072")))
            model.save(out / "policy.zip")
            print("SAVED", out, flush=True)
        elif mode == "eval" and checkpoint:
            model = PPO.load(checkpoint, device="cuda:0")
            with torch.inference_mode():
                obs, _ = env.reset()
                import csv
                import time
                from benchmarks import aggregate
                total = int(os.getenv("EPISODES","100"))
                if total < 1:
                    raise ValueError("EPISODES must be positive")
                quota = [total//count + int(i<total%count) for i in range(count)]
                returns = torch.zeros(count,device="cuda:0")
                lengths = torch.zeros_like(returns,dtype=torch.long)
                rows = []
                while len(rows)<total:
                    act, _ = model.predict(obs["policy"].cpu().numpy(), deterministic=True)
                    action = torch.as_tensor(act,device="cuda:0")
                    if not torch.isfinite(action).all():
                        raise ValueError("Nonfinite action")
                    obs,reward,term,trunc,info = env.step(action)
                    if not torch.isfinite(reward).all() or not torch.isfinite(obs["policy"]).all():
                        raise ValueError("Nonfinite rollout")
                    returns += reward
                    lengths += 1
                    done = term | trunc
                    for i in done.nonzero().flatten().tolist():
                        if quota[i]:
                            win = int(info["success"][i])
                            reason = "success" if win else "failure" if term[i] else "timeout"
                            rows.append([task,i,cfg.seed,"ppo",int(lengths[i]),float(returns[i]),
                                         reason,win,str(Path(checkpoint).resolve())])
                            quota[i] -= 1
                    returns[done] = 0
                    lengths[done] = 0
                    if int(lengths.max())>env.unwrapped.max_episode_length+1:
                        raise RuntimeError("Missing episode termination")
                out = Path(os.environ["TABLE_OUT"])/f"eval_{time.time_ns()}"
                out.mkdir(parents=True)
                with (out/"ppo_episodes.csv").open("x",newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["task","env","seed","controller","steps","return","reason","success","checkpoint"])
                    w.writerows(rows)
                aggregate(out)
                print("EVAL",out,flush=True)
        else:
            raise ValueError("For eval set CHECKPOINT to a policy.zip")
    finally:
        env.close()
finally:
    app.close()
