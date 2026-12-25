"""One scripted Cartesian rollout per environment. Does not load learned weights."""
import csv
import math
import os
from pathlib import Path

import numpy as np
import torch
from isaaclab.utils.math import compute_pose_error, quat_apply, quat_apply_inverse
from tabletop import GEO, HINGE, PLATE, TRAY


def waypoints(name, s):
    def point(t, xyz, grip, yaw=0.):
        dest = torch.zeros_like(s[:, 18:21]) + s.new_tensor(xyz) if isinstance(xyz, tuple) else xyz
        quat = s.new_tensor([0., math.cos(yaw/2), math.sin(yaw/2), 0.]).expand(len(s), 4)
        return t, torch.cat((dest, quat, dest.new_full((len(s), 1), grip)), 1)

    yield 0, torch.cat((s[:, 18:25], s.new_ones((len(s), 1))), 1)
    if name == "brush":
        x, y, _ = PLATE
        yield point(50, (x-.052, y-.08, .09), 0.)
        yield point(85, (x-.052, y-.08, .033), 0.)
        for i, (dx, dy) in enumerate([(-.052,.08), (.0,.08), (.0,-.08), (.052,-.08), (.052,.08)]):
            yield point(145+i*60, (x+dx, y+dy, .033), 0.)
    elif name == "door":
        x, y, z = GEO["handle"]

        def handle(angle, extra=0.):
            return (HINGE[0]+(x-extra)*math.cos(angle)-y*math.sin(angle),
                    HINGE[1]+(x-extra)*math.sin(angle)+y*math.cos(angle), z)

        yield point(60, handle(0, .095), 1., math.pi/2)
        yield point(95, handle(0), 1., math.pi/2)
        yield point(115, handle(0), -.8, math.pi/2)
        for i in range(1, 21):
            angle = .115 * min(i, 20-i)
            yield point(115+14*i, handle(angle), -.8, math.pi/2+angle)
        yield point(420, handle(0), 1., math.pi/2)
    elif name == "tidy":
        for i in range(2):
            base = 215*i
            xy = s[:, 37+3*i:39+3*i].clone()
            high = torch.cat((xy, xy.new_full((len(s), 1), .24)), 1)
            low = torch.cat((xy, xy.new_full((len(s), 1), .085)), 1)
            x, y = TRAY[0] + (2*i-1)*.046, TRAY[1]
            yield point(base+42, high, 1.)
            yield point(base+69, low, 1.)
            yield point(base+84, low, -.45)
            yield point(base+111, high, -.45)
            yield point(base+154, (x,y,.24), -.45)
            yield point(base+180, (x,y,.108), -.45)
            yield point(base+193, (x,y,.108), 1.)
            yield point(base+215, (x,y,.26), 1.)


def control(e, s, target):
    # Fixed-base Panda. Map desired tool position to the hand link origin.
    q = torch.nn.functional.normalize(target[:, 3:7]).contiguous()
    offset = target.new_tensor([0., 0., .14 if e.task == "brush" else .103])
    hand = target[:, :3] - quat_apply(q, offset.expand(len(s), 3).contiguous())
    pos = e.robot.data.body_pos_w[:, e.hand] - e.scene.env_origins
    dp, dr = compute_pose_error(pos, s[:, 21:25].contiguous(), hand, q)
    jac = e.robot.root_physx_view.get_jacobians()[:, e.hand-1, :, :7]
    err = torch.cat((dp, dr), 1).unsqueeze(-1)
    jt = jac.transpose(1, 2)
    dq = (jt @ torch.linalg.solve(jac @ jt + .0025*torch.eye(6, device=s.device), err)).squeeze(-1)
    action = (s[:, :7] + .6*dq - e.targets[:, :7]) / .035
    return torch.cat((action.clamp(-1, 1), target[:, 7:8]), 1)


def references(e,state):
    # Pre-action world points. These are task proxies, not observed contacts.
    tip = state[:,18:21]
    if e.task=="door":
        goal = tip+state[:,37:40]  # handle offset
    elif e.task=="brush":
        goal = tip.new_tensor(PLATE).expand_as(tip)
    else:
        bottles = state[:,37:43].reshape(-1,2,3)
        nearest = (bottles-tip[:,None]).norm(dim=-1).argmin(1)
        goal = bottles[torch.arange(len(tip),device=tip.device),nearest]
    points = torch.stack((tip,goal),1)+e.scene.env_origins[:,None]
    cam = e.camera.data
    quat = cam.quat_w_ros[:,None].expand(-1,2,-1).reshape(-1,4)
    local = quat_apply_inverse(quat,(points-cam.pos_w[:,None]).reshape(-1,3)).reshape(-1,2,3)
    projected = local@cam.intrinsic_matrices.transpose(1,2)
    uv = projected[:,:,:2]/projected[:,:,2:].clamp_min(1e-6)/256
    valid = (local[:,:,2]>0)&((uv>=0)&(uv<1)).all(-1)
    return torch.where(valid[:,:,None],uv,-1.).cpu().numpy()


def run(env, state, seed):
    e = env.unwrapped
    path = Path(os.environ["TRIAL_DIR"])
    n = len(state)
    schedule = list(waypoints(e.task, state.clone()))
    active = set(range(n))
    totals = [0.]*n
    summary = []
    frames = [[] for _ in range(n)]
    stride = int(os.getenv("RGB_STRIDE","4"))
    if stride < 1:
        raise ValueError("RGB_STRIDE must be positive")
    if hasattr(e,"camera"):
        for _ in range(4):
            e.sim.render()
    with (path / (e.task + "_steps.csv")).open("x", newline="") as file:
        out = csv.writer(file)
        out.writerow(["env", "step", "pre_tip_x", "pre_tip_y", "pre_tip_z", "reward",
                      "return", "terminated", "timeout", "success", "progress"] + [f"a{i}" for i in range(8)])
        for t in range(1, e.max_episode_length+2):
            target = schedule[-1][1]
            for (a, u), (b, v) in zip(schedule, schedule[1:]):
                if a < t <= b:
                    target = torch.lerp(u, v, (t-a)/(b-a))
                    break
            action = control(e, state, target)
            if not torch.isfinite(action).all():
                raise ValueError("Non-finite action")
            if hasattr(e,"camera") and (t-1)%stride==0:
                pixels = e.camera.data.output["rgb"].cpu().numpy()
                uv = references(e,state)
                for i in active:
                    frames[i].append((t-1,pixels[i].copy(),uv[i].copy()))
            before = state[:, 18:21].tolist()
            obs, reward, term, timeout, info = env.step(action)
            state = obs["policy"]
            if not torch.isfinite(state).all() or not torch.isfinite(reward).all():
                raise ValueError("Non-finite observation or reward")
            for i in sorted(active):
                r, end, limit, win = float(reward[i]), bool(term[i]), bool(timeout[i]), bool(info["success"][i])
                totals[i] += r
                out.writerow([i, t, *before[i], r, totals[i], end, limit, win, float(info["progress"][i]), *action[i].tolist()])
                if end or limit:
                    reason = "success" if win else "failure" if end else "timeout"
                    summary.append([e.task, i, seed, "scripted_dls", t, totals[i], reason, int(win)])
                    if frames[i]:
                        steps, rgb, proxy = zip(*frames[i])
                        rgb = np.stack(rgb)
                        if rgb.dtype != np.uint8 or rgb.shape[1:] != (256,256,3) or not rgb.any():
                            raise ValueError("Invalid camera output")
                        with (path/f"{e.task}_rgb_{i}.npz").open("xb") as archive:
                            np.savez_compressed(archive,steps=steps,rgb=rgb,success=int(win),proxy_uv=np.stack(proxy))
                    active.remove(i)
            if not active:
                break
    if active:
        raise RuntimeError("Incomplete episodes")
    with (path / (e.task + "_episodes.csv")).open("x", newline="") as file:
        out = csv.writer(file)
        out.writerow(["task", "env", "seed", "controller", "steps", "return", "reason", "success"])
        out.writerows(summary)
    print("TRIAL", e.task, len(summary), "wins", sum(r[-1] for r in summary), flush=True)
