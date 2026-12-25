"""Isaac Lab 2.3 direct environments. Import only after AppLauncher."""
import json
import os
from pathlib import Path

import gymnasium as gym
import torch
import isaaclab.sim as sim
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply
from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG
from pxr import UsdGeom, UsdPhysics

ASSETS = Path(os.environ["TABLE_ASSETS"]).resolve()
GEO = json.loads((ASSETS / "geometry.json").read_text())
PREFIX = "/World/envs/env_.*/"
HINGE = (.64, -.22, 0.)
TRAY = (.49, .19, 0.)
PLATE = (.49, 0., 0.)


@configclass
class TableCfg(DirectRLEnvCfg):
    decimation = 4
    episode_length_s = 15.
    action_space = 8
    observation_space = 72
    state_space = 0
    scene = InteractiveSceneCfg(num_envs=4, env_spacing=2.5, replicate_physics=True)
    sim = sim.SimulationCfg(dt=1/120, render_interval=4)
    task: str = "brush"


def usd(name):
    return sim.UsdFileCfg(usd_path=str(ASSETS / (name + ".usda")))


class TableEnv(DirectRLEnv):
    def _setup_scene(self):
        self.task = self.cfg.task
        robot = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path=PREFIX + "Robot")
        if os.getenv("PANDA_USD"):
            robot.spawn.usd_path = os.environ["PANDA_USD"]
        self.robot = Articulation(robot)
        self.scene.articulations["robot"] = self.robot
        table = sim.CuboidCfg(size=(1.2, 1.1, .06), collision_props=sim.CollisionPropertiesCfg())
        table.func(PREFIX + "Table", table, translation=(.35, 0., -.03))
        self.items = []
        self.door = None
        if self.task == "door":
            self.door = Articulation(ArticulationCfg(
                prim_path=PREFIX + "Door", spawn=usd("door"), actuators={},
                init_state=ArticulationCfg.InitialStateCfg(pos=HINGE)))
            self.scene.articulations["door"] = self.door
        elif self.task == "tidy":
            tray = usd("tray")
            tray.func(PREFIX + "Tray", tray, translation=TRAY)
            for i, x in enumerate((.38, .57)):
                name = f"bottle{i}"
                item = RigidObject(RigidObjectCfg(
                    prim_path=PREFIX + name, spawn=usd(name),
                    init_state=RigidObjectCfg.InitialStateCfg(pos=(x, -.16, GEO["height"]/2 + .001))))
                self.items.append(item)
                self.scene.rigid_objects[name] = item
        else:
            plate = usd("plate")
            plate.func(PREFIX + "Plate", plate, translation=PLATE)
            # A fixed cylindrical brush tool on the hand, not a free spinning wheel.
            stage = self.sim.stage
            hand = next(p for p in stage.Traverse() if p.GetName() == "panda_hand"
                        and p.HasAPI(UsdPhysics.RigidBodyAPI))
            tool = UsdGeom.Cylinder.Define(stage, hand.GetPath().AppendChild("Brush"))
            tool.CreateAxisAttr("X")
            tool.CreateRadiusAttr(.022)
            tool.CreateHeightAttr(.09)
            tool.AddTranslateOp().Set((0., 0., .14))
            UsdPhysics.CollisionAPI.Apply(tool.GetPrim())
        if os.getenv("RECORD_RGB") == "1":
            from isaaclab.sensors import TiledCamera, TiledCameraCfg
            camera_cfg = TiledCameraCfg(
                prim_path=PREFIX+"Camera", width=256, height=256, data_types=["rgb"],
                spawn=sim.PinholeCameraCfg(focal_length=20., horizontal_aperture=24.,
                                           clipping_range=(.02,10.)),
                offset=TiledCameraCfg.OffsetCfg(pos=(.48,-.88,.95),
                                                rot=(.9238795,.3826834,0.,0.),convention="opengl"))
            self.camera = TiledCamera(camera_cfg)
            self.scene.sensors["camera"] = self.camera
        self.scene.clone_environments(copy_from_source=False)
        light = sim.DomeLightCfg(intensity=1800.)
        light.func("/World/Light", light)

    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        self.hand = self.robot.find_bodies("panda_hand")[0][0]
        self.targets = self.robot.data.default_joint_pos.clone()
        self.actions = torch.zeros((self.num_envs, 8), device=self.device)
        self.covered = torch.zeros((self.num_envs, 25), dtype=torch.bool, device=self.device)
        self.opened = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.hold = torch.zeros_like(self.episode_length_buf)
        self.prev = torch.zeros(self.num_envs, device=self.device)
        v = torch.linspace(-.08, .08, 5, device=self.device)
        self.grid = torch.cartesian_prod(v, v)

    def _reset_idx(self, ids):
        if ids is None:
            ids = self.robot._ALL_INDICES
        super()._reset_idx(ids)
        for arm in (self.robot, self.door):
            if arm is None:
                continue
            q = arm.data.default_joint_pos[ids].clone()
            if arm is self.robot:
                q[:, :7] += .025 * (torch.rand_like(q[:, :7]) * 2 - 1)
                self.targets[ids] = q
                arm.set_joint_position_target(q, env_ids=ids)
            arm.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
        for item in self.items:
            state = item.data.default_root_state[ids].clone()
            state[:, :3] += self.scene.env_origins[ids]
            state[:, :2] += .035 * (torch.rand_like(state[:, :2]) * 2 - 1)
            item.write_root_state_to_sim(state, env_ids=ids)
        self.actions[ids] = 0
        self.covered[ids] = False
        self.opened[ids] = False
        self.hold[ids] = 0
        self.prev[ids] = 0

    def _pre_physics_step(self, actions):
        self.actions = actions.clamp(-1, 1)
        lim = self.robot.data.soft_joint_pos_limits[:, :7]
        self.targets[:, :7] = (self.targets[:, :7] + .035*self.actions[:, :7]).clamp(
            lim[..., 0], lim[..., 1])
        self.targets[:, 7:] = .02 * (self.actions[:, 7:] + 1)

    def _apply_action(self):
        self.robot.set_joint_position_target(self.targets)

    def _features(self, update=False):
        data = self.robot.data
        origin = self.scene.env_origins
        quat = data.body_quat_w[:, self.hand]
        offset = .14 if self.task == "brush" else .103
        pos = data.body_pos_w[:, self.hand] - origin
        tip = pos + quat_apply(quat, pos.new_tensor([0., 0., offset]).expand_as(pos).contiguous())
        feat = pos.new_zeros((self.num_envs, 32))
        feat[:, ("brush", "door", "tidy").index(self.task)] = 1
        fail = torch.zeros_like(self.opened)
        if self.task == "brush":
            delta = tip - pos.new_tensor(PLATE)
            axis = quat_apply(quat, pos.new_tensor([1., 0., 0.]).expand_as(pos).contiguous())
            d = self.grid[None] - delta[:, None, :2]
            along = (d * axis[:, None, :2]).sum(-1)
            near = (d - along[..., None]*axis[:, None, :2]).norm(dim=-1) < .015
            touch = ((delta[:, 2] - .034).abs() < .003) & (axis[:, 2].abs() < .08)
            if update:
                self.covered |= near & (along.abs() < .045) & touch[:, None]
            feat[:, 3:28] = self.covered.float()
            feat[:, 28:31] = delta
            frac = self.covered.float().mean(1)
            score = 6*frac - 2*(delta - pos.new_tensor([0., 0., .034])).norm(dim=1)
            done = frac >= .8
        elif self.task == "door":
            q = self.door.data.joint_pos[:, 0]
            dq = self.door.data.joint_vel[:, 0]
            x, y, z = GEO["handle"]
            grip = torch.stack((x*q.cos()-y*q.sin(), x*q.sin()+y*q.cos(), q*0+z), 1)
            diff = grip + pos.new_tensor(HINGE) - tip
            if update:
                self.opened |= q >= 1.0472
            feat[:, 3:6] = diff
            feat[:, 6:9] = torch.stack((q, dq, self.opened.float()), 1)
            score = 3*torch.where(self.opened, 2.0944-q, q) - 2*diff.norm(dim=1)
            done = self.opened & (q.abs() < .0873) & (dq.abs() < .15)
        else:
            xyz = torch.stack([o.data.root_pos_w-origin for o in self.items], 1)
            vel = torch.stack([o.data.root_vel_w for o in self.items], 1)
            diff = xyz - pos.new_tensor(TRAY)
            inside = (diff[..., :2].abs() < pos.new_tensor([.09, .07])).all(-1)
            inside &= (diff[..., 2] - (.008 + GEO["height"]/2)).abs() < .012
            still = (vel[..., :3].norm(dim=-1) < .04) & (vel[..., 3:].norm(dim=-1) < .3)
            feat[:, 3:9] = xyz.flatten(1)
            feat[:, 9:21] = vel.flatten(1)
            feat[:, 21:23] = inside.float()
            feat[:, 23:26] = pos.new_tensor(TRAY)
            reach = (xyz-tip[:, None]).norm(dim=-1).masked_fill(inside, 2.).min(1).values
            score = 3*inside.float().sum(1) - diff[..., :2].norm(dim=-1).sum(1)
            score -= torch.where(inside.all(1), 0., reach)
            done = (inside & still).all(1) & ((xyz-tip[:, None]).norm(dim=-1) > .12).all(1)
            fail = (xyz[..., 2] < -.04).any(1)
        feat[:, 31] = self.hold.float()/15
        return torch.cat((data.joint_pos, data.joint_vel, tip, quat, self.targets,
                          feat, data.body_vel_w[:, self.hand]), 1), score, done, fail

    def _get_dones(self):
        snapshot, score, done, fail = self._features(True)
        self.hold = torch.where(done, self.hold + 1, 0)
        success = self.hold >= 15
        self.reward = torch.where(self.episode_length_buf > 1, score-self.prev, 0.)
        self.reward += 10*success.float() - 3*fail.float() - .001*self.actions.square().sum(1)
        self.prev = score
        self.extras["success"] = success
        # Capture progress before DirectRLEnv auto-resets completed slots.
        if self.task == "brush":
            progress = self.covered.float().mean(1)
        elif self.task == "door":
            progress = self.door.data.joint_pos[:,0].clone()
        else:
            progress = snapshot[:,55:57].sum(1)
        self.extras["progress"] = progress
        return success | fail, self.episode_length_buf >= self.max_episode_length

    def _get_rewards(self):
        return self.reward

    def _get_observations(self):
        return {"policy": self._features()[0]}


for task in ("brush", "door", "tidy"):
    gym.register(id=f"GTAQ-{task}-v0", entry_point=TableEnv, disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": TableCfg(task=task)})
