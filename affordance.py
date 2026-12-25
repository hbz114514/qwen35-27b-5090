"""RGB-only multi-task heads and held-out diagnostics."""
from collections import defaultdict
import json
import subprocess
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from affordance_data import ANSWERS, QA, REAL, ratings, extra_rows
from supervision import safe


def extra_rgb(root,row,sync):
    item = row["item"]
    if row["ds"]=="R":
        indices = np.linspace(0,item["frames"]-1,8,dtype=int)
        files = [REAL+item["media"][view] for view in ("front","wrist")]
        select = "select="+"+".join(f"eq(n\\,{i})" for i in indices)+","
        length = 8
    else:
        files = [QA+name for name in item["images"]]
        select,length = "",1
    frames = []
    for name in files:
        command = ["ffmpeg","-nostdin","-loglevel","error","-threads","4","-i",str(safe(root,name)),
                   "-an","-vf",select+"scale=256:256:force_original_aspect_ratio=decrease,"
                   "pad=256:256:(ow-iw)/2:(oh-ih)/2",*sync,"-pix_fmt","rgb24","-f","rawvideo","pipe:1"]
        raw = subprocess.check_output(command,timeout=240)
        frames.append(np.frombuffer(raw,np.uint8).reshape(length,256,256,3))
    return np.stack(frames,axis=1).reshape(-1,256,256,3)


def epoch_rows(rows,extra,cfg,epoch):
    from supervision import schedule
    result = schedule(rows,cfg,epoch)
    if not extra:
        return result
    rng = np.random.default_rng(cfg["seed"]+epoch)
    # Keep first optimization step temporal for the existing gradient check.
    # Exercise both extra paths in an eight-step smoke run.
    extra = list(extra)
    for i,ds in enumerate(("R","Q")):
        choices = [j for j in range(i,len(extra)) if extra[j]["ds"]==ds]
        j = rng.choice(choices)
        extra[i],extra[j] = extra[j],extra[i]
    slots = [2,4]+list(rng.choice(len(result)+len(extra)-5,len(extra)-2,replace=False)+5)
    for i,row in sorted(zip(slots,extra),key=lambda x:x[0]):
        result.insert(int(i),row)
    return result


class Interaction(nn.Module):
    def __init__(self,dim,vocab,levels):
        super().__init__()
        self.vocab,self.levels = vocab,levels
        sizes = {key:len(v) for key,v in vocab.items()}
        sizes.update({k:len(v) for k,v in levels.items()})
        sizes.update(functions=len(vocab["action"]),pose=9,delta=3,approach=1,hand=102,joint=1,joint_delta=1,qa=len(ANSWERS))
        self.shared = nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,256),nn.GELU())
        self.heads = nn.ModuleDict({k:nn.Linear(256,n) for k,n in sizes.items()})
        self.local = nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,64),nn.GELU())
        self.query = nn.Linear(256,128)
        self.register_buffer("grid",torch.stack(torch.meshgrid(
            (torch.arange(8)+.5)/8,(torch.arange(8)+.5)/8,indexing="xy"),-1).reshape(64,2))

    def maps(self,h,spatial):
        # Query each of the original 8x8 visual tokens with contextual temporal features.
        local = self.local(spatial.float().reshape(len(h),64,-1))
        query = self.query(h).reshape(len(h),2,64)
        return torch.bmm(query,local.transpose(1,2))/8

    def centres(self,logits):
        return logits.softmax(-1)@self.grid

    def losses(self,z,spatial,row,targets):
        h = self.shared(z)
        losses,metrics = {},{}
        def classify(key,label,levels=None):
            logits = self.heads[key](h[-1:])
            y = torch.tensor([label],device=z.device)
            losses[key] = F.cross_entropy(logits,y)
            pred = int(logits.argmax())
            metrics[key+"_correct"] = float(pred==label)
            if levels is not None:
                metrics[key+"_abs"] = abs(levels[pred]-levels[label])
                return levels[pred]

        if row["ds"]=="R":
            item = row["item"]
            total = 0
            for key,label,levels in ratings(item):
                if self.levels[key]!=levels:
                    raise ValueError(key)
                total += classify(key,label,levels)
            if item["total"] is not None and len(losses)==len(item["rubric"]):
                metrics["total_mae"] = abs(total-item["total"])
                metrics["full_score_correct"] = float((total==1)==(item["total"]==1))
        elif row["ds"]=="Q":
            classify("qa",ANSWERS.index(row["item"]["answer"]))
        else:
            for key,values in targets.items():
                if key in self.vocab:
                    classify(key,values)
                    continue
                y = torch.as_tensor(values,device=z.device,dtype=torch.float32)
                if key=="functions":
                    # Observed functions only. Unobserved tool/action pairs are unknown.
                    logits = self.heads[key](h[-1])
                    losses[key] = -(y/y.sum()*logits.log_softmax(-1)).sum()
                    if "action" in targets:
                        metrics["function_top3"] = float((logits.topk(3).indices==targets["action"]).any())
                    continue
                if key=="uv":
                    logits = self.maps(h,spatial)
                    valid = y.isfinite().all(-1)
                    if valid.any():
                        uv = y[valid]
                        d = (uv[:,None]-self.grid).square().sum(-1)
                        soft = (-d/(2*.07**2)).softmax(-1)
                        losses[key] = -(soft*logits[valid].log_softmax(-1)).sum(-1).mean()
                        error = (self.centres(logits)[valid]-uv).norm(dim=-1)
                        for j,role in enumerate(("tool","target")):
                            if valid[:,j].any():
                                idx = valid[:,j]
                                diff = self.centres(logits.detach())[idx,j]-y[idx,j]
                                metrics[role+"_px"] = float(diff.norm(dim=-1).mean()*256)
                        metrics["centre_px"] = float(error.detach().mean()*256)
                        metrics["constant_centre_px"] = float((uv-.5).norm(dim=-1).mean()*256)
                    continue
                if not len(y):
                    continue
                # Predict the next sampled displacement using only the causal prefix.
                pred = self.heads[key](h[:len(y)])
                scale = {"delta":25.,"approach":25.,"joint_delta":10.}.get(key,1.)
                valid = y.isfinite()
                if valid.any():
                    losses[key] = F.smooth_l1_loss(pred[valid],y[valid]*scale)
                    metrics[key+"_mae"] = float((pred.detach()[valid]/scale-y[valid]).abs().mean())
                    if key=="pose" and valid.all():
                        metrics["relative_position_m"] = float((pred.detach()[:,:3]-y[:,:3]).norm(dim=1).mean())
                        cols = pred.detach()[:,3:].reshape(-1,3,2)
                        basis = y[:,3:].reshape(-1,3,2)
                        def matrix(c):
                            a = F.normalize(c[:,:,0],dim=1)
                            b = F.normalize(torch.linalg.cross(a,c[:,:,1]),dim=1)
                            return torch.stack((a,torch.linalg.cross(b,a),b),dim=-1)
                        trace = (matrix(cols)*matrix(basis)).sum((1,2))
                        metrics["rotation_deg"] = float(torch.rad2deg(((trace-1)/2).clamp(-1,1).acos()).mean())
                    if key=="delta" and valid.all():
                        moving = y.norm(dim=1)>.005
                        if moving.any():
                            metrics["direction_cosine"] = float(F.cosine_similarity(
                                pred.detach()[moving],y[moving]).mean())
                    if key=="approach":
                        moving = valid & (y.abs()>.005)
                        if moving.any():
                            metrics["approach_sign_correct"] = float(
                                (pred.detach()[moving].sign()==y[moving].sign()).float().mean())
        if not losses:
            return z.sum()*0,{}
        metrics.update({"loss_"+k:float(v.detach()) for k,v in losses.items()})
        return torch.stack(list(losses.values())).mean(),metrics


@torch.inference_mode()
def evaluate(root,records,output,encode,model,data,decode,sync,source,limit=0):
    rows = [r for r in records if r["part"]=="val"]+extra_rows(root,records,"val")
    stats = defaultdict(list)
    seen = defaultdict(int)
    output.mkdir(parents=True)
    with (output/"per_clip.jsonl").open("x") as f:
        for row in rows:
            ds = row["ds"]
            if limit and seen[ds]>=limit:
                continue
            seen[ds] += 1
            if ds in ("T","A"):
                safe(root,row["video"])
                step = row["step"]
                first = max(0,(row["n"]-15*step-1)//2)
                ticks = np.arange(first,min(row["n"],first+16*step),step)
                targets = data.targets(row,ticks)
                rgb = decode(row,ticks)
            else:
                rgb,targets = extra_rgb(root,row,sync),{}
            z,spatial = encode(rgb)
            _,values = model.losses(z,spatial,row,targets)
            if ds=="Q" and row["item"].get("reverse_answer"):
                rev,unused = encode(rgb[::-1].copy())
                pred = int(model.heads["qa"](model.shared(rev)[-1]).argmax())
                values["reverse_correct"] = float(ANSWERS[pred]==row["item"]["reverse_answer"])
            for key,value in values.items():
                stats[ds+"/"+key].append(value)
            predictions = {}
            if ds=="T":
                h = model.shared(z)
                for key in ("tool","target","action","functions"):
                    labels = model.vocab["action" if key=="functions" else key]
                    predictions[key] = [labels[i] for i in model.heads[key](h[-1]).topk(3).indices.tolist()]
                if "uv" in targets:
                    maps = model.maps(h,spatial)
                    from spatial_preview import preview
                    if seen[ds]<=24:
                        preview(output/f"fixed_{seen[ds]:03d}.png",rgb,targets["uv"],
                                model.centres(maps).cpu().numpy())
                    predictions.update(ticks=ticks.tolist(),uv=model.centres(maps).tolist(),
                                       heatmap=maps.softmax(-1).reshape(-1,2,8,8).tolist(),
                                       direction_delta=model.heads["delta"](h).div(25).tolist())
            print(json.dumps(dict(k=row["k"],ds=ds,metrics=values,predictions=predictions),
                             allow_nan=False),file=f,flush=True)
    result = dict(checkpoint=source,counts=dict(seen),limit=limit,
                  metrics={k:dict(mean=float(np.mean(v)),n=len(v)) for k,v in stats.items()})
    (output/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result)
