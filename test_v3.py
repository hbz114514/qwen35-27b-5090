"""Offline V3 tests. No backbone, parameter updates or Isaac Lab."""
import collections
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
import numpy as np
import torch

archive = os.getenv("TEMPORAL_ROOT")
os.environ.setdefault("TEMPORAL_ROOT",".")
import temporal as t
from affordance_data import Labels, extra_rows, ratings
from affordance import Interaction, extra_rgb, epoch_rows, evaluate
from trace_probe import EPISODES,episode
from evaluate_temporal import replay


class Replay(unittest.TestCase):
    def test_proxy(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/"door_steps.csv").write_text("env,step,progress\n0,4,0\n0,8,1\n")
            uv = np.full((3,2,2),.25)
            uv[0,0] = -1
            np.savez(path/"door_rgb_0.npz",rgb=np.zeros((3,256,256,3),np.uint8),
                     steps=[0,4,8],success=0,proxy_uv=uv)
            replay(tmp,path/"out",lambda x:np.zeros((len(x),3)),"dummy",
                   lambda x:np.full((len(x),2,2),.25))
            result = json.loads((path/"out/replay.json").read_text())
            self.assertEqual(result["metrics"]["door/tcp_model_px"]["frames"],2)
            self.assertEqual(result["metrics"]["door/task_point_model_px"]["mean_px"],0)


@unittest.skipUnless(archive,"Needs TEMPORAL_ROOT")
class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rows = t.dataset()
        cls.labels = Labels(t.ROOT,cls.rows)
        cls.extras = extra_rows(t.ROOT,t.manifest(),"train")

    def test_data(self):
        counts = collections.Counter()
        for row in self.rows+[x for x in t.manifest() if x["part"]=="val"]:
            values = self.labels.targets(row,np.arange(0,row["n"],row["step"]))
            for key in ("pose","hand","uv"):
                if key in values:
                    counts[row["part"],key]+=1
                    self.assertTrue(np.isfinite(values[key]).all(),row["k"])
            if "uv" in values:
                # Guard against accidental reuse of the inverse calibration.
                self.assertLess(np.linalg.norm(values["uv"].mean((0,1))-.5),.22)
            if "ego" in row["video"]:
                self.assertNotIn("uv",values)
        self.assertEqual(counts,{("train","pose"):2103,("train","hand"):107,("train","uv"):1957,
                                 ("val","pose"):203,("val","hand"):29,("val","uv"):190})
        print("V3 targets",counts)

    def test_split(self):
        val = extra_rows(t.ROOT,t.manifest(),"val")
        self.assertEqual(collections.Counter(x["ds"] for x in self.extras),{"Q":73,"R":67})
        self.assertEqual(collections.Counter(x["ds"] for x in val),{"Q":7,"R":17})
        self.assertFalse({x["k"] for x in self.extras}&{x["k"] for x in val})
        self.assertEqual(sum(len(list(ratings(x["item"]))) for x in self.extras+val if x["ds"]=="R"),251)
        cfg = dict(t.settings(),sampling="balanced",arctic=.25,zero=.25)
        plan = epoch_rows(self.rows,self.extras,cfg,0)
        self.assertEqual(len(plan),2750)
        self.assertEqual({x["ds"] for x in plan[:8]},set("ATRQ"))
        self.assertEqual(plan,epoch_rows(self.rows,self.extras,cfg,0))
        self.assertEqual(sum(episode(t.ROOT,k)[2]["steps"] for k in EPISODES),1897)

    def test_heads(self):
        model = Interaction(16,self.labels.vocab,self.labels.levels)
        samples = [next(r for r in self.rows if s in r["video"]) for s in ("allo_resized","view_0")]
        samples += [self.extras[0],self.extras[-1],next(x for x in self.extras+
                    extra_rows(t.ROOT,t.manifest(),"val") if x["k"]=="L12")]
        for r in samples:
            z = torch.randn(8,16,requires_grad=True)
            tokens = torch.randn(8,8,8,16)
            y = self.labels.targets(r,np.arange(8)*r["step"]) if "step" in r else {}
            loss,metrics = model.losses(z,tokens,r,y)
            if r["k"]=="L12":
                self.assertNotIn("loss_twist_lid__grasp",metrics)
            loss.backward()
            self.assertTrue(torch.isfinite(loss) and z.grad.abs().sum()>0)
        for module in (model.local,model.query,model.heads["hand"],model.heads["qa"],
                       model.heads["functions"],model.heads["pose"]):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters()))

    @unittest.skipUnless(shutil.which("ffmpeg"),"Needs ffmpeg")
    def test_decode(self):
        for r,n in ((self.extras[0],16),(self.extras[-1],8)):
            self.assertEqual(extra_rgb(t.ROOT,r,t.sync_args()).shape,(n,256,256,3))
        def encode(rgb):
            return torch.zeros(len(rgb),16),torch.zeros(len(rgb),8,8,16)
        model = Interaction(16,self.labels.vocab,self.labels.levels)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"test"
            records = sorted(t.manifest(),key=lambda r:"ego" in r["video"])
            evaluate(t.ROOT,records,out,encode,model,self.labels,t.decode_rgb,t.sync_args(),"dummy",1)
            result = json.loads((out/"metrics.json").read_text())
            self.assertTrue((out/"fixed_001.png").read_bytes().startswith(b"\x89PNG"))
            self.assertEqual(result["counts"],dict(T=1,A=1,Q=1,R=1))
            self.assertIn("T/centre_px",result["metrics"])


if __name__=="__main__":
    unittest.main()
