"""Offline action-conditioned transition probe. Never exports controller weights."""
import json
import os
from pathlib import Path
import numpy as np
from affordance_data import lines

EPISODES = ("S1","S2","U1","U2")


def episode(root,key):
    raw = lines(root,f"Real4/evidence/sim/Pose_Progress_Pilot/inputs/{key}/trace.jsonl")
    end = raw.pop()
    task = [x["task"] for x in raw]
    def field(name,src=raw):
        return np.asarray([x[name] for x in src],dtype=float)
    def state(name):
        return field(name,task)
    action = field("action")
    q = field("q")
    if (action.shape!=(len(raw),8) or q.shape!=(len(raw),7)
            or not np.array_equal(field("step"),np.arange(len(raw)))
            or not np.allclose(np.diff(field("simulation_time_s")),1/15)
            or not np.array_equal(q,state("joint_position"))
            or not np.array_equal(field("q_reference_before_action")[1:],action[:-1,:7])
            or not np.allclose(state("tcp_position"),field("reward_tcp_position_world"))):
        raise ValueError("Unexpected trace alignment "+key)
    cover = key.startswith("S")
    prefix = "cover_" if cover else ""
    tcp = state("tcp_position")
    rotation = state("tcp_rotation")
    goal = state(prefix+"grasp_position")
    grasp_r = state(prefix+"grasp_rotation")
    inverse = rotation.transpose(0,2,1)
    rel = (inverse@(goal-tcp)[...,None]).squeeze(-1)
    orient = (inverse@grasp_r).reshape(len(q),9)
    contact = np.stack([field("finger_contact_left"),field("finger_contact_right"),
                        state("cover_grasped" if cover else "usb_grasped")],axis=1)
    progress = state("current_cover_open_progress" if cover else "current_insertion_progress")
    if not np.isin(contact,[0,1]).all():
        raise ValueError(key)
    features = np.column_stack([q,field("dq"),action,field("gripper_width_m"),rel,orient])
    labels = np.column_stack([contact,progress])
    labels = np.column_stack([labels[1:],np.diff(tcp,axis=0)])
    if not np.isfinite(features).all() or not np.isfinite(labels).all():
        raise ValueError(key)
    return features[:-1],labels,dict(steps=len(q),success=bool(end["success"]),
        grasp_frames=int(contact[:,2].sum()),bilateral=int((contact[:,:2].sum(1)==2).sum()),
        min_grasp_distance_m=float(np.linalg.norm(rel,axis=1).min()))


def probe(root,out):
    data = {key:episode(root,key) for key in EPISODES}
    results = {}
    for key,(x,y,summary) in data.items():
        # One held-out episode, standardization fitted only on the remaining three.
        train = [v for k,v in data.items() if k!=key]
        a = np.concatenate([v[0] for v in train])
        b = np.concatenate([v[1] for v in train])
        mean,std = a.mean(0),a.std(0).clip(1e-5)
        a = (a-mean)/std
        coef = np.linalg.solve(a.T@a+10*np.eye(a.shape[1]),a.T@(b-b.mean(0)))
        pred = ((x-mean)/std)@coef+b.mean(0)
        for i,name in enumerate(("left","right","grasp")):
            actual,guess = y[:,i]>.5,pred[:,i]>=.5
            denom = int(actual.sum()+guess.sum())
            summary[name+"_f1"] = float(2*(actual&guess).sum()/denom) if denom else None
        summary["progress_mae"] = float(np.abs(y[:,3]-pred[:,3]).mean())
        summary["tcp_delta_mae_m"] = float(np.abs(y[:,4:]-pred[:,4:]).mean())
        summary["zero_delta_mae_m"] = float(np.abs(y[:,4:]).mean())
        results[key] = summary
    out.mkdir(parents=True)
    (out/"trace.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    print(results)


if __name__=="__main__":
    probe(Path(os.environ["TEMPORAL_ROOT"]).resolve(),Path(os.environ["V2_ROOT"])/"trace")
