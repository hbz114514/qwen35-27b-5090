"""V3 weak labels. No execution of serialized MANO objects."""
import json
import pickletools
from functools import lru_cache
from pathlib import Path
import numpy as np
from supervision import Auxiliary, safe

ROLES = ("action", "tool", "target")
ANSWERS = ["变近","变远","不变","增大","减小"]
REAL = "Real4/real/"
QA = "Experiments/physical_QA/"


def parts(label):
    values = [x.strip() for x in label.strip("()").split(",")]
    if len(values)!=3 or not all(values):
        raise ValueError(label)
    return dict(zip(ROLES,values))


def lines(root, name):
    with safe(root,name).open(encoding="utf-8-sig") as f:
        return list(map(json.loads,f))


def extra_rows(root, records, split):
    real = lines(root, REAL+"human84.jsonl")
    if len({x["round_id"] for x in real})!=len(real):
        raise ValueError("Duplicate Real4 round")
    if {x["session"] for x in real if x["split"]=="train"} & {
            x["session"] for x in real if x["split"]=="validation"}:
        raise ValueError("Real4 leakage")
    result = []
    for x in real:
        if x["split"] == ("train" if split=="train" else "validation"):
            for view in ("front","wrist"):
                safe(root,REAL+x["media"][view])
            result.append(dict(ds="R",k=x["id"],item=x))
    excluded = {x["sequence"] for x in lines(root,"TACO/human/labels.jsonl")}
    keys = {(r["ds"],r["seq"]) for r in records if r["part"]==split}
    for x in lines(root,QA+"evidence.jsonl"):
        ds = {"TACO":"T","ARCTIC":"A"}[x["dataset"]]
        seq = x["key"].replace("/","_")
        if (ds,seq) not in keys or (ds=="T" and seq in excluded):
            continue
        if len(x["images"])!=8 or x["answer"] not in ANSWERS:
            raise ValueError(x["uid"])
        for image in x["images"]:
            safe(root,QA+image)
        result.append(dict(ds="Q",k=x["uid"],item=x))
    return result


def ratings(item):
    scores = {x["step_id"]:x for x in item["scores"]}
    for step in item["rubric"]:
        row = scores.get(step["id"],{})
        if row.get("status")=="rated" and row.get("score") is not None:
            levels = [v[0] for v in step["levels"]]
            yield item["task"]+"__"+step["id"],levels.index(row["score"]),levels


def mano(path,n):
    # Inspect byte payloads in this specific numeric layout without unpickling.
    with path.open("rb") as f:
        if np.lib.format.read_magic(f)!=(1,0):
            raise ValueError(path)
        shape,_,dtype = np.lib.format.read_array_header_1_0(f)
        if shape!=() or not dtype.hasobject:
            raise ValueError(path)
        ops = list(pickletools.genops(f))
    strings = [v for op,v,_ in ops if op.name=="BINUNICODE"]
    if strings!=["O8","|","left","rot","f4","<","pose","trans","shape","fitting_err","right"]:
        raise ValueError(f"Unknown MANO layout {path.name}")
    payload = [v for op,v,_ in ops if isinstance(v,bytes) and len(v)>50]
    sizes = [3,45,3]*2
    if [len(b) for b in payload]!=[4*n*k for k in sizes]:
        raise ValueError(path)
    return np.concatenate([np.frombuffer(b,dtype="<f4").reshape(n,k)
                           for b,k in zip(payload,sizes)],axis=1)


def project(xyz,cal):
    # Pinhole approximation. The 256-square letterbox contains ~188 rows of RGB.
    u = xyz @ np.array(cal["K"]).reshape(3,3).T
    xy = u[...,:2]/np.maximum(u[...,2:],1e-8)
    xy = xy/np.array(cal["imgSize"])
    valid = (xyz[...,2]>0)&np.isfinite(xy).all(-1)&((xy>=0)&(xy<1)).all(-1)
    xy[...,1] = (34+188*xy[...,1])/256
    return np.where(valid[...,None],xy,np.nan).astype("float32")


def rotations(m):
    return (np.isfinite(m).all((1,2)) &
            np.isclose(m[:,3,:],[0,0,0,1],atol=1e-4).all(1) &
            np.isclose(np.linalg.det(m[:,:3,:3]),1,atol=.005) &
            np.isclose(m[:,:3,:3].transpose(0,2,1)@m[:,:3,:3],np.eye(3),atol=.005).all((1,2)))


class Labels(Auxiliary):
    def __init__(self,root,rows):
        super().__init__(root,rows)
        self.vocab = {k:sorted({parts(x)[k] for x in self.classes}) for k in ROLES}
        self.vocab["relation"] = self.classes
        # Empirical prior built exclusively from training triples.
        self.functions = {}
        for triple in self.classes:
            item = parts(triple)
            self.functions.setdefault(item["tool"],set()).add(item["action"])
        self.levels = {}
        for x in lines(root,REAL+"human84.jsonl"):
            if x["split"]=="train":
                for key,_,levels in ratings(x):
                    if self.levels.setdefault(key,levels)!=levels:
                        raise ValueError(key)

    @lru_cache(maxsize=64)
    def taco(self,seq,n):
        item = self.index["T",seq]
        def load(field):
            return np.load(safe(self.root,item[field]),allow_pickle=False)
        tool,target = load("tool"),load("target")
        with load("pose") as f:
            cw = f["T_cw"]
            meta = json.loads(str(f["meta"]))
            valid = f["valid"].reshape(-1).astype(bool)
            if (meta["seq"]!=seq or str(meta["cam"])!="21218078" or
                    not np.array_equal(f["frames"],np.arange(n)) or
                    not np.allclose(cw@tool,f["T_co"],atol=1e-4,equal_nan=True)):
                raise ValueError(seq)
        calpath = f"TACO/auto/calibration/{item['triplet']}/{seq}/calibration.json"
        cal = json.loads(safe(self.root,calpath).read_text())["21218078"]
        extrinsic = np.eye(4)
        extrinsic[:3,:3] = np.reshape(cal["R"],(3,3))
        extrinsic[:3,3] = cal["T"]
        if cal["imgSize"]!=[2048,1500] or not np.allclose(cw@extrinsic,np.eye(4),atol=1e-4):
            raise ValueError(seq)
        valid &= rotations(tool)&rotations(target)
        rel = np.full((n,4,4),np.nan)
        rel[valid] = np.linalg.solve(target[valid],tool[valid])
        pose = np.concatenate((rel[:,:3,3],rel[:,:3,:2].reshape(n,6)),1)
        # Archive T_cw is the inverse of the RGB projection extrinsic.
        # Overlay checks on the fixed camera require direct R @ X + T.
        uv = project(np.stack([(extrinsic@m)[:,:3,3] for m in (tool,target)],1),cal)
        uv[~valid] = np.nan
        return pose.astype("float32"),uv

    @lru_cache(maxsize=32)
    def arctic(self,seq,n,video):
        q = self.trajectory("A",seq,video,n)
        if q is None:
            return None
        base = f"ARCTIC/pose/data/raw_seqs/{seq[:3]}/{seq[4:]}"
        obj = np.load(safe(self.root,base+".object.npy"),allow_pickle=False)
        with np.load(safe(self.root,self.index["A",seq]["track_04"]),allow_pickle=False) as f:
            if not np.array_equal(f["source_frame_ids"],np.arange(n)) or not np.allclose(obj[:,0],q[:,0]):
                raise ValueError(seq)
        hand = mano(safe(self.root,base+".mano.npy"),n)
        for start in (0,51):
            side = hand[:,start:start+51]
            side[(np.abs(side).max(1)>20)|(np.abs(side).max(1)==0)] = np.nan
        return hand,q.astype("float32")

    def targets(self,row,ticks):
        if row["ds"]=="A":
            track = self.arctic(row["seq"],row["n"],row["video"])
            if track is None:
                return {}
            hand,q = track
            return dict(hand=hand[ticks],joint=q[ticks],joint_delta=np.diff(q[ticks],axis=0))
        label = self.label(row)
        targets = {k:self.vocab[k].index(v) for k,v in dict(parts(label),relation=label).items()
                   if v in self.vocab[k]}
        item = parts(label)
        if item["tool"] in self.functions:
            targets["functions"] = np.array([a in self.functions[item["tool"]]
                                              for a in self.vocab["action"]],dtype="float32")
        pose,uv = self.taco(row["seq"],row["n"])
        pos = pose[ticks,:3]
        targets.update(pose=pose[ticks],delta=np.diff(pos,axis=0),
                       approach=np.diff(np.linalg.norm(pos,axis=1))[:,None])
        video = Path(row["video"]).name
        if "21218078" in video or "_allo_" in video:
            targets["uv"] = uv[ticks]
        return targets
