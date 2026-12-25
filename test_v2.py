"""CPU-only checks. Set TEMPORAL_ROOT for the full archive test."""
import json
import os
from pathlib import Path
import random
import tempfile
import unittest
import numpy as np
from unittest.mock import patch

archive = os.getenv("TEMPORAL_ROOT")
os.environ.setdefault("TEMPORAL_ROOT",".")
import temporal as t
import evaluate_temporal as ev
from benchmarks import aggregate


class Checks(unittest.TestCase):
    def test_mask(self):
        r = dict(n=30,step=2,intervals=[[0,10,True,False],[8,30,False,True]])
        x = np.arange(30)
        y = t.targets(r,x)
        w = t.weights(r,x,y,dict(mask=True))
        self.assertEqual(w[8,1],1)
        self.assertEqual(w[-1,2],0)
        self.assertTrue((w[:,0]==1).all())
        self.assertTrue((t.sample(r,random.Random(2),True)<30).all())
        r["intervals"] = [[0,10,True,False]]
        y = t.targets(r,x)
        self.assertEqual(y[10,0],0)
        self.assertEqual(y[10,2],1)
        self.assertEqual(t.weights(r,x,y,dict(mask=True))[0,1],0)

    def test_windows(self):
        for n in (1,15,16,17,48,97):
            p = ev.predict(n,3,lambda x:x,lambda x:np.tile(x[:,None],(1,3)))
            np.testing.assert_allclose(p[:,0],np.minimum(np.arange(n),3*((n-1)//3)))
        row = dict(n=20,intervals=[[3,11,False,False]],ranges=[[1,5,10,12]])
        p = t.targets(row,np.arange(20))
        self.assertEqual(ev.decode(p,.5,1,5),row["intervals"])
        self.assertEqual(ev.summary([ev.measure(row,row["intervals"])])["interval50_f1"],1)
        self.assertEqual(ev.measure(dict(n=20,intervals=[]),row["intervals"])["zero"],[1,1])

    def test_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"door_episodes.csv").write_text("task,controller,steps,seed,reason,success,return\ndoor,scripted_dls,9,42,timeout,0,-1\n")
            aggregate(root)
            self.assertIn(",1,1,0,1,0,0.0,", (root/"benchmark.csv").read_text())
            (root/"door_steps.csv").write_text("env,step,progress\n0,4,0\n0,8,1\n")
            np.savez(root/"door_rgb_0.npz",rgb=np.zeros((3,256,256,3),np.uint8),steps=[0,4,8],success=0)
            ev.replay(tmp,root/"out",lambda x:np.zeros((len(x),3)),"dummy")
            self.assertEqual(json.loads((root/"out/replay.json").read_text())["episodes"][0]["steps"],[0,4,8])

    @unittest.skipUnless(archive,"TEMPORAL_ROOT not set")
    def test_archive(self):
        rows = t.dataset()
        with patch.dict(os.environ,{"SAMPLING":"balanced","ZERO_WEIGHT":"0.25","ARCTIC_SHARE":"0.25"}):
            cfg = t.settings()
        seq = t.schedule(rows,cfg,0)
        self.assertEqual(seq,t.schedule(rows,cfg,0))
        self.assertEqual(len({(r["ds"],r["seq"]) for r in seq}),2066)
        data = t.Auxiliary(t.ROOT,rows)
        self.assertEqual(len(data.classes),134)
        counts = t.collections.Counter()
        for r in {(r["ds"],r["seq"]):r for r in rows}.values():
            x = data.motion(r,np.arange(0,r["n"],r["step"]))
            if x is not None:
                self.assertTrue(np.isfinite(x).all())
                counts[r["ds"]] += 1
        self.assertEqual(counts,{"T":1957,"A":107})
        refs = list(ev.references(t.ROOT,t.manifest(),["val","T100","fixed","A01"]))
        self.assertEqual(len(refs),442)
        for r in refs:
            ev.measure(r,r["auto"])
        print("V2 epoch",len(seq),"motion",counts,"evaluation",len(refs))


if __name__=="__main__":
    unittest.main()
