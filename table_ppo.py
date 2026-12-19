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
                episodes = wins = 0
                while episodes < int(os.getenv("EPISODES", "100")):
                    act, _ = model.predict(obs["policy"].cpu().numpy(), deterministic=True)
                    obs, _, term, trunc, info = env.step(torch.as_tensor(act, device="cuda:0"))
                    episodes += (term | trunc).sum().item()
                    wins += info["success"].sum().item()
                print(task, wins, episodes, wins/episodes, flush=True)
        else:
            raise ValueError("For eval set CHECKPOINT to a policy.zip")
    finally:
        env.close()
finally:
    app.close()
