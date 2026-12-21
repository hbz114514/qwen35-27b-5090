"""Read-only archive audit. No model imports, no pickle, no training."""
import csv
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

root = Path(sys.argv[1]).resolve()
def path(name):
    p = (root / name).resolve()
    if not p.is_relative_to(root):
        raise ValueError("path outside archive")
    return p

def readj(name):
    return json.loads(path(name).read_text(encoding="utf-8-sig"))

def index(name):
    with path("index/" + name + ".csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def info(obj):
    if isinstance(obj, dict):
        return {k: type(v).__name__ for k,v in list(obj.items())[:55]}
    if isinstance(obj, list):
        return [len(obj), info(obj[0]) if obj else None]
    return type(obj).__name__

def show(*a):
    print(*a, flush=True)

def labels():
    rows = readj(next(root.glob("Experiments/*/qwen_time_*/labels.json")))
    show("split", Counter((r["ds"], r["part"]) for r in rows))
    train = [r for r in rows if r["part"] == "train" and r["ds"] in ("T","A")]
    for ds, name in [("T","TACO"),("A","ARCTIC")]:
        rr = [r for r in train if r["ds"] == ds]
        src = {r["sequence"]:r for r in index(name)}
        seq = {r["seq"] for r in rr}
        held = {r["seq"] for r in rows if r["ds"] == ds and r["part"]!="train"}
        show(ds,len(rr),"unique",len(seq),"unknown",len(seq-src.keys()),"held",len(held),"overlap",len(seq&held),
             "empty",sum(not r["intervals"] for r in rr),"events",sum(len(r["intervals"]) for r in rr),
             "clipped",sum(l or h for r in rr for a,b,l,h in r["intervals"]),
             "out",sum(a<0 or b>r["n"] for r in rr for a,b,*_ in r["intervals"]))
        show("stride",Counter(r["step"] for r in rr),"video",Counter("/".join(r["video"].split("/")[:2]) for r in rr))
        show("fields",list(rr[0]),"join",[(k,sum(r["video"]==src.get(r["seq"],{}).get(k) for r in rr)) for k in ("best_video","video_05","video_09")])
        if ds=="T":
            show("train human",Counter(src[s]["human_status"] for s in seq if s in src),"triplets",len({src[s]["triplet"] for s in seq if s in src}))
        else:
            show("train objects",Counter(s.split("_")[1] for s in seq))
    rng = random.Random(42)
    rng.shuffle(train)
    ys = []
    for r in train:
        step,n = r["step"],r["n"]
        end = max(0,n-1-step*15)
        start = rng.randint(0,end)
        if r["intervals"] and rng.random()<.7:
            a = rng.choice(r["intervals"])
            start = min(end,max(0,int(rng.choice(a[:2]))-rng.randrange(16)*step))
        t = np.arange(start,min(n,start+16*step),step)
        y = np.zeros((len(t),3))
        for a,b,l,h in r["intervals"]:
            y[(t>=a)&(t<b),0]=1
            for j,f,skip in [(1,a,l),(2,b,h)]:
                if not skip:
                    y[:,j]=np.maximum(y[:,j],np.exp(-.5*((t-f)/4.)**2))
        ys.append(y)
    w = np.array([1.,4.,4.])
    p = np.mean([y.mean(0) for y in ys],0)
    pred = w*p/(1-p+w*p)
    cost = lambda m: -(w*m*np.log(pred)+(1-m)*np.log(1-pred)).mean()
    show("GT replay frames",sum(map(len,ys)),"mean",p,"const",pred,"cost",cost(p))
    log = Path("resume1.log")
    if log.exists():
        matches=re.findall(r"SFT step=(\d+) epoch=1 ds=(\w+) loss=(\S+)",log.read_text(errors="replace"))
        if len(matches)==len(train) and all(int(a)==i+1 and b==train[i]["ds"] for i,(a,b,c) in enumerate(matches)):
            losses = np.array([float(c) for a,b,c in matches])
            for subset in ("all","T","A","last500"):
                idx=[i for i,r in enumerate(train) if subset=="all" or subset==r["ds"] or (subset=="last500" and i>=len(train)-500)]
                show(subset,"model",round(losses[idx].mean(),6),"constant",round(cost(np.mean([ys[i].mean(0) for i in idx],0)),6))
        else:
            show("step alignment failed")

def scan(name,fields,arrays,jsons,cats):
    rows=index(name)
    show(name,len(rows))
    for k in cats:
        show(k,Counter(r[k] for r in rows).most_common(9))
    counts=Counter()
    schema=Counter()
    shapes=Counter()
    errors=Counter()
    examples={}
    for r in rows:
        for k in fields:
            try:
                if not r[k]:
                    continue
                p=path(r[k])
                if not p.is_file() or not p.stat().st_size:
                    continue
                counts[k]+=1
                if k in jsons:
                    o=readj(r[k])
                    examples.setdefault(k,info(o))
                    if isinstance(o,dict):
                        schema.update(o.keys())
                    counts[k+"-parsed"]+=1
                if k in arrays:
                    data=np.load(p,allow_pickle=False)
                    expected=int(r.get("frames") or r.get("pose_frames") or 0)
                    def check(key,x):
                        shapes[(key,str(x.shape[1:]),str(x.dtype))]+=1
                        if len(x.shape) and x.shape[0]==expected:
                            counts[key+"-len"]+=1
                        if np.issubdtype(x.dtype,np.number) and not np.isfinite(x).all():
                            counts[key+"-nonfinite"]+=1
                    if isinstance(data,np.ndarray):
                        check(k,data)
                    else:
                        with data:
                            for key in data.files:
                                try:
                                    check(key,data[key])
                                except Exception as exc:
                                    errors[(key,type(exc).__name__)]+=1
            except Exception as exc:
                errors[(k,type(exc).__name__)]+=1
    show("files",dict(counts))
    show("array",shapes.most_common(50))
    show("json",examples)
    show("errors",errors)
    show("keycounts",schema.most_common(45))

if __name__=="__main__":
    labels()
    scan("Real4","annotation front wrist".split(),[],["annotation"],["task","rated"])
    scan("ARCTIC","track_04 events_file video_05 video_09".split(),["track_04"],["events_file"],["view0_status","raw_views"])
    scan("TACO","pose tool target annotation best_video".split(),["pose","tool","target"],["annotation"],
         "ready human_status needs_review T_status E_status".split())
    show("END")

def coverage():
    from collections import defaultdict
    paths = [s[66:] for s in path("SHA256SUMS").read_text().splitlines() if len(s)>66]
    show("manifest",len(paths),len(set(paths)),Counter(p.split("/")[0] for p in paths))
    for key in ["ARCTIC/pose/data/", "ARCTIC/pose/paired11/", "Real4/evidence/sim/", "TACO/geometry/", "Experiments/physical_QA/"]:
        pp=[p for p in paths if p.startswith(key)]
        show(key,len(pp),Counter(Path(p).suffix for p in pp).most_common(10))
        show(Counter(Path(p).name for p in pp).most_common(5))
        if "data/" in key:
            show(Counter(p.split(".")[-2].split("/")[-1] for p in pp).most_common(6))
            for kind in ["object","mano","smplx","egocam"]:
                sample=next((p for p in pp if p.endswith("."+kind+".npy")),None)
                if sample:
                    with path(sample).open("rb") as f:
                        ver=np.lib.format.read_magic(f)
                        show(kind,np.lib.format.read_array_header_1_0(f) if ver==(1,0) else ver)
        if "sim/" in key:
            show([p[len(key):] for p in pp if p.endswith((".csv",".npz",".jsonl"))][:6])
    shown=Counter()
    for r in index("Real4"):
        if r["annotation"]:
            o=readj(r["annotation"])
            if not shown[o["task"]]:
                show(o["task"],str(o["rubric"])[:160],str(o["scores"])[:70])
            shown[o["task"]]+=1
    show("usable",shown)
    rows=readj(next(root.glob("Experiments/*/qwen_time_*/labels.json")))
    for ds in "TA":
        sets=defaultdict(set)
        for r in rows:
            if r["ds"]==ds:
                sets[r["part"]].add(r["seq"])
        for k,v in sets.items():
            show(ds,k,len(v),{l:len(v&b) for l,b in sets.items() if k!=l})
    rr=[r for r in rows if r["ds"]=="T" and r["part"]=="train"]
    show("TACO train brush",len([r for r in rr if r["group"]=="(brush, roller, plate)"]),len({r["seq"] for r in rr if r["group"]=="(brush, roller, plate)"}))
    for name in ["TACO","ARCTIC"]:
        rr=index(name)
        show(name,"examples",[(k,v) for k,v in rr[0].items() if k in ("pose","tool","target","frames","valid_frames","fps","triplet")])
        if name=="TACO":
            show("TACO stats",Counter(r["fps"] for r in rr).most_common(5),len({r["triplet"] for r in rr}),sum(r["frames"]==r["valid_frames"] for r in rr))
        else:
            show("ARCTIC",sum(int(r["pose_frames"] or 0) for r in rr),sum(int(r["current_events"] or 0) for r in rr))
    show("paths checked",len(paths),"absent/empty",sum(not (root/p).is_file() or (root/p).stat().st_size==0 for p in paths if not Path(p).is_absolute() and ".." not in Path(p).parts))

