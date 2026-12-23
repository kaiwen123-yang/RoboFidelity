"""Read-only tests for the long-run design, qualification and Warp evidence."""
import json
import hashlib
from pathlib import Path
from statistics import median
import importlib.util
import unittest

from tools import rf_long23 as run
from tools import rf_report23 as report

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/long23"


def load(name):
    return json.loads((DATA/name).read_bytes())


class LongProtocol(unittest.TestCase):
    def test_plan(self):
        r=load("registration.json")
        tasks,rows=run.design(None)
        self.assertEqual(len(tasks),550)
        self.assertEqual(len(rows),550)
        self.assertIsNone(r["deadline"])
        self.assertEqual(r["plan"],report.GPU)
        self.assertEqual(r["previous"],run.PREVIOUS)
        self.assertEqual(r["steps"],list(range(64,513,64)))
        self.assertEqual(r["cohorts"],{k:v for k,v in rows.items() if v["stage"]=="gpu"})
        self.assertEqual(r["order"],[t["id"]for t in tasks if t["lane"]=="gpu"])
        self.assertEqual([k[3:]for k in r["order"][:11]],[k[3:]for k in r["order"][11:][::-1]])
        for t in tasks:
            self.assertTrue(t["alone"])
            if t["lane"]=="judge":
                self.assertEqual(t["needs"],[rows[t["id"]]["parent"]])
        for k,h in r["source"].items():
            self.assertEqual(hashlib.sha256((ROOT/k).read_bytes()).hexdigest(),h,k)
        for k,item in r["cohorts"].items():
            self.assertEqual(len(set(item["seeds"])),24)
            for u in run.STEPS:
                a=[s for i in range(3)for s in rows[f"{k}-e{u}-{i}"]["seeds"]]
                self.assertEqual(a,item["seeds"])
        self.assertFalse(set(rows["b1-v24"]["seeds"]) & set(rows["b2-v24"]["seeds"]))

    def test_no_single_hit_or_survivor_shortcut(self):
        def score(u,s):
            return dict(seed=s,qualified=(u==448 and s<2) or (u==512 and s in (1,2)),
                        strict=850,fall=0,joint_limit=0,nonfinite=0,warnings=0)
        hits,hist=report.qualify({u:[score(u,s) for s in range(24)] for u in run.STEPS})
        self.assertEqual(hits,{1:512})
        self.assertEqual(hist[-1]["pair"],[1])
        x=dict(history=hist,delivery_s=[99],actual_s=101,qualified_gpu_h=1,training_s=60)
        y=dict(x,training_s=30,delivery_s=[],qualified_gpu_h=0)
        self.assertIsNone(report.contrast(x,y)["time_gain"])
        y=dict(y,delivery_s=[56],history=[dict(hist[-1],fall=1)])
        self.assertIsNone(report.contrast(x,y)["time_gain"])
        self.assertEqual(report.contrast(x,x)["time_gain"],1)

    def test_identity_guard(self):
        states={str(k):{"learner":"a"}for k in run.STEPS}
        a=dict(initial="i",schedule="s",trace=["x","y"],snapshots=states)
        out=report.compare({1:a},{1:dict(a,trace=["x","z"])})
        self.assertFalse(out["exact"])
        self.assertEqual(out["differences"][0]["first_update"],2)

    def test_warp_gates(self):
        for name in ("true","false"):
            d=load("warp-"+name+".json")
            self.assertEqual(d["source"],hashlib.sha256((ROOT/"robofidelity/warp23.cu").read_bytes()).hexdigest())
            self.assertEqual(len(d["rows"]),30)
            for key,z in d["rows"].items():
                self.assertEqual(len(z["reference"]),8)
                self.assertIsNone(z["repeat"])
                self.assertEqual(z["eligible"],z["actual"]==z["reference"] and not z["bad"] and not z["near_plane"])
                self.assertEqual(z["eligible"],name=="false")
                if z["eligible"]:
                    self.assertEqual(z["newton"][0],z["newton"][1])
                    self.assertEqual(len(z["ms"]["warp"]),6)
                    self.assertAlmostEqual(z["gain"],median(z["ms"]["scalar"])/median(z["ms"]["warp"]))
                else:
                    self.assertIsNone(z["gain"])
                    self.assertTrue(z["first"])

    @unittest.skipUnless(importlib.util.find_spec("torch"),"needs Torch")
    def test_three_tiles(self):
        import torch as t
        from types import SimpleNamespace as NS
        from tools import rf_worker23,rf_wide
        t.set_num_threads(1)
        t.manual_seed(23)
        def make(seed,n):
            dev=t.device("cpu")
            bank=rf_wide.Bank(n,dev)
            gen=[bank.assign(i,seed+i)[0]for i in range(n)]
            return NS(s=n,w=16,device=dev,gen=gen,bank=bank,a=NS(),sim=NS(scale=t.tensor([.18,.32,.4]*4)))
        pooled=make(23,24)
        refs=[make(23+i*8,8)for i in range(3)]
        rf_worker23.install(pooled)
        for _ in range(2):
            rnd=lambda *shape:t.randn(24,32,16,*shape)
            batch=[rnd(45),rnd(12),rnd(),rnd(),rnd(),rnd()>2,rnd()>1,rnd(),rnd(6),rnd(),rnd()]
            pooled.learn(batch)
            for i,ref in enumerate(refs):
                sl=slice(i*8,i*8+8)
                rf_wide.Pool.learn(ref,[x[sl]for x in batch])
                for attr in ("p","m","v"):
                    for x,y in zip(getattr(ref.bank,attr),getattr(pooled.bank,attr),strict=True):
                        self.assertTrue(t.equal(x,y[sl]))
                self.assertTrue(t.equal(ref.bank.step,pooled.bank.step[sl]))
                self.assertTrue(all(t.equal(g.get_state(),v.get_state())for g,v in zip(ref.gen,pooled.gen[sl],strict=True)))
