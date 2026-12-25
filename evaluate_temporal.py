"""Sliding-window inference. Human labels are loaded separately from automatic references."""
import json
import os
from pathlib import Path
from collections import defaultdict
import numpy as np
from supervision import safe


def references(root, records, parts):
    def read(name):
        with safe(root,name).open(encoding="utf-8-sig") as f:
            yield from map(json.loads,f)
    t = {x["sample"]:x for x in read("TACO/human/labels.jsonl") if x["source"]=="T100"}
    a = {x["clip_id"]:x for x in read("ARCTIC/RGB/A01/human.jsonl")}
    for r in records:
        part = r["part"]
        if part not in parts:
            continue
        row = dict(r, auto=r["intervals"], report=part+"_"+r["ds"])
        if part in ("fixed","T100"):
            key = r["k"].removeprefix("fixed")
            if key=="T015":
                continue
            item = t[key]
            ann = item["annotation"]
            if item["sequence"]!=r["seq"] or ann["frames"]!=r["n"]:
                raise ValueError(key)
            row["ranges"] = [[i["start_lo"],i["start_hi"],i["end_lo"],i["end_hi"]]
                             for i in ann["intervals"]]
            row["intervals"] = [[(s+h)//2,(e+b)//2,i["left_censored"],i["right_censored"]]
                                for (s,h,e,b),i in zip(row["ranges"],ann["intervals"])]
        elif part=="A01":
            item = a[r["k"]]
            if item["frame_count"]!=r["n"]:
                raise ValueError(r["k"])
            row.update(report="A01_"+item["role"], object_review=item["object_review"],
                       intervals=[[i["start_frame"], i["end_frame"]+1,
                                   i["left_censored"],i["right_censored"]] for i in item["segments"]])
        elif part!="val":
            raise ValueError(part)
        yield row


def predict(n, stride, load, forward):
    ticks = np.arange(0,n,stride)
    scores = np.zeros((len(ticks),3))
    counts = np.zeros((len(ticks),1))
    for first in range(0,len(ticks),8):
        sl = slice(first,first+16)
        scores[sl] += forward(load(ticks[sl]))
        counts[sl] += 1
        if first+16>=len(ticks):
            break
    scores /= counts
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite prediction")
    return np.stack([np.interp(np.arange(n), ticks, s) for s in scores.T],1)


def decode(p, threshold, minimum, radius=0):
    edges = np.flatnonzero(np.diff(np.r_[False,p[:,0]>=threshold,False]))
    intervals = []
    for a,b in edges.reshape(-1,2):
        if b-a < minimum:
            continue
        if radius:
            def refine(t,j):
                lo = max(0,t-radius)
                values = p[lo:t+radius+1,j]
                if not len(values) or values.max()<.5 or np.ptp(values)<1e-6:
                    return t
                return lo+int(np.argmax(values))
            left,right = refine(a,1),refine(b,2)
            if (right-left>=minimum and left>=(intervals[-1][1] if intervals else 0)
                    and right<=len(p) and not np.any(p[b:right,0]>=threshold)):
                a,b = left,right
        intervals.append([int(a),int(b),False,False])
    return intervals


def matches(pred, gt, quality, cut):
    candidates = sorted(((quality(x,y),i,j) for i,x in enumerate(pred)
                         for j,y in enumerate(gt)), reverse=True)
    used, taken = set(), set()
    for q,i,j in candidates:
        if q>=cut and i not in used and j not in taken:
            used.add(i)
            taken.add(j)
    return [len(used),len(pred),len(gt)]


def measure(row, pred):
    gt, n = row["intervals"],row["n"]
    def bits(iv):
        mask = np.zeros(n,bool)
        for a,b,*_ in iv:
            mask[a:b] = True
        return mask
    x,y = bits(pred),bits(gt)
    def iou(a,b):
        return max(0,min(a[1],b[1])-max(a[0],b[0])) / (max(a[1],b[1])-min(a[0],b[0]))
    out = {"active":[int((x&y).sum()),int(x.sum()),int(y.sum())],
           "interval50":matches(pred,gt,iou,.5),
           "zero":[int(not gt and bool(pred)),int(not gt)]}
    for j,name in enumerate(("start","end")):
        ranges = [row["ranges"][k][2*j:2*j+2] if "ranges" in row else [i[j],i[j]]
                  for k,i in enumerate(gt) if not i[j+2]]
        for tol in (5,10):
            pts = [i[j] for i in pred if not i[j+2] and not any(
                g[j+2] and abs(i[j]-g[j])<=tol for g in gt)]
            out[name+str(tol)] = matches(pts,ranges,lambda x,r:-max(0,r[0]-x,x-r[1]),-tol)
    return out


def summary(stats):
    res = {"videos":len(stats)}
    for key in stats[0]:
        v = np.sum([s[key] for s in stats],0).tolist()
        if key=="zero":
            res.update(zero_count=v[1],zero_fp_rate=v[0]/v[1] if v[1] else None)
        else:
            res[key+"_f1"] = 2*v[0]/sum(v[1:]) if sum(v[1:]) else None
            if key=="active":
                res["active_iou"] = v[0]/(sum(v[1:])-v[0]) if sum(v[1:])>v[0] else None
    return res


def evaluate(root, records, output, forward, decode_rgb, source):
    parts = set(os.getenv("EVAL_PARTS","val").split(","))
    if not parts or not parts <= {"val","T100","fixed","A01"}:
        raise ValueError(parts)
    threshold = float(os.getenv("ACTIVE_THRESHOLD",".5"))
    minimum = int(os.getenv("MIN_DURATION","1"))
    radius = int(os.getenv("REFINE_RADIUS","0"))
    limit = int(os.getenv("EVAL_LIMIT","0"))
    if not 0<threshold<1 or minimum<1 or limit<0 or radius<0:
        raise ValueError("Invalid decoder configuration")
    stats = defaultdict(list)
    output.mkdir(parents=True)
    with (output/"predictions.jsonl").open("x") as f:
        for r in references(root, records, parts):
            group = r["report"]
            if limit and len(stats[group])>=limit:
                continue
            safe(root,r["video"])
            # Decode a video only once, including the last partial window.
            frames = decode_rgb(r,np.arange(0,r["n"],r["step"]))
            p = predict(r["n"],r["step"],lambda ticks:frames[ticks//r["step"]],forward)
            del frames
            pred = decode(p,threshold,minimum,radius)
            stats[group].append(measure(r,pred))
            if r["part"]!="val":
                stats[group+"_auto"].append(measure(r,r["auto"]))
            for name,iv in (("always",[[0,r["n"],False,False]]),("never",[])):
                stats[group+"_"+name].append(measure(r,iv))
            print(json.dumps(dict(r,pred=pred,prob=p.round(5).tolist())),file=f,flush=True)
            print(group,r["k"],len(pred),flush=True)
    if not stats:
        raise ValueError("No evaluation rows")
    report = dict(checkpoint=source, threshold=threshold, minimum=minimum, radius=radius, limit=limit,
                  metrics={k:summary(v) for k,v in stats.items()})
    (output/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report)


def replay(folder, output, forward, source, locate=None):
    output.mkdir(parents=True)
    import csv
    rows = []
    errors = defaultdict(list)
    for path in sorted(Path(folder).rglob("*_rgb_*.npz")):
        task, env = path.stem.split("_rgb_")
        trace = path.with_name(task+"_steps.csv")
        with trace.open(newline="") as f:
            progress = {int(r["step"]):float(r["progress"]) for r in csv.DictReader(f)
                        if r["env"]==env}
        with np.load(path,allow_pickle=False) as data:
            rgb = data["rgb"]
            if rgb.shape[1:]!=(256,256,3) or not len(rgb):
                raise ValueError(path)
            p = predict(len(rgb),1,lambda ticks:rgb[ticks],forward)
            steps = data["steps"].tolist()
            if len(steps)!=len(p) or steps[0]!=0 or not np.all(np.diff(steps)>0):
                raise ValueError(path)
            # Step zero is before the first action, so skip it for association.
            values = np.array([progress[i] for i in steps[1:]])
            changes = np.abs(np.diff(values))
            scores = p[2:,0]
            correlation = None
            if len(scores)>1 and np.ptp(changes)>0 and np.ptp(scores)>0:
                correlation = float(np.corrcoef(changes,scores)[0,1])
            spatial = {}
            if locate is not None:
                centres = np.concatenate([locate(rgb[i:i+16]) for i in range(0,len(rgb),16)])
                if not np.isfinite(centres).all():
                    raise ValueError(path)
                spatial["predicted_uv"] = centres.tolist()
                if "proxy_uv" in data:
                    ref = data["proxy_uv"]
                    if ref.shape!=centres.shape:
                        raise ValueError(path)
                    spatial["proxy_uv"] = ref.tolist()
                    from spatial_preview import preview
                    preview(output/f"proxy_{len(rows):04d}.png",rgb,ref,centres)
                    spatial["preview"] = f"proxy_{len(rows):04d}.png"
                    for j,name in enumerate(("tcp","task_point")):
                        valid = ((ref[:,j]>=0)&(ref[:,j]<1)).all(1)
                        spatial[name+"_valid"] = int(valid.sum())
                        if valid.any():
                            for method,guess in (("model",centres[:,j]),("constant",np.full_like(ref[:,j],.5))):
                                distances = np.linalg.norm(guess[valid]-ref[valid,j],axis=1)*256
                                key = name+"_"+method+"_px"
                                spatial[key] = float(distances.mean())
                                errors[task+"/"+key].extend(distances.tolist())
            rows.append(dict(spatial=spatial,episode=str(path.relative_to(folder)),steps=steps,
                             progress_after_reset_frame=values.tolist(),active_change_corr=correlation,
                             success=int(data["success"]),mean_active=float(p[:,0].mean()),
                             probabilities=p.round(5).tolist()))
    if not rows:
        raise ValueError("No recorded episodes")
    metrics = {k:dict(mean_px=float(np.mean(v)),frames=len(v),
                      within_32px=float(np.mean(np.array(v)<=32))) for k,v in errors.items()}
    (output/"replay.json").write_text(json.dumps(dict(checkpoint=source,episodes=rows,metrics=metrics),
                                                allow_nan=False))
    print(metrics)
    print("Scored recordings",len(rows))
