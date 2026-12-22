"""Offline cross-robot denominator, release binding and matched-throughput checks."""
import hashlib
import sys
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tools import rf_cross_bench as b

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/cross22"


def read(p):return json.loads(p.read_bytes())


class Bench(unittest.TestCase):
    def test_denominators(self):
        cfg=b.graph(DATA)
        self.assertEqual(cfg["gpu_after"],["../../next22/device/lanes-complete.json#plan","==",b.PRIOR])
        self.assertIsNone(cfg["deadline"])
        keys=[x["id"] for x in cfg["tasks"]]
        self.assertEqual(len(set(keys)),24)
        self.assertEqual([k[3:]for k in keys[:12]],[k[3:]for k in keys[:11:-1]])
        for name in b.RUNS:
            waves=b.partitions(name,1876001)
            self.assertEqual([s for group in waves for proc in group for s in proc],list(range(1876001,1876025)))
            self.assertTrue(all((len(group),len(group[0]))==b.RUNS[name]for group in waves))
        self.assertEqual(len(b.partitions("B0",100)),6)
        self.assertEqual(b.RUNS["B1"],(3,8))
        self.assertEqual(b.RUNS["B1repeat"],b.RUNS["B1"])
        self.assertEqual(len(b.partitions("B1",100)),1)

    def test_retained_evidence(self):
        v=read(DATA/"v3-proof.json")
        self.assertTrue(v["verified"])
        self.assertEqual(v["differences"],0)
        self.assertEqual(v["checks"],v["seeds"]*2*v["updates"]*v["fields"])
        self.assertEqual(len(set(v["digests"].values())),1)
        self.assertFalse(v["timed"])
        r=read(DATA/"release.json")["assets"]
        self.assertEqual(sum(a["members"]for a in r.values()),297)
        for name,n in (("baseline",32),("challenge",16)):
            data=read(DATA/(name+".json"))
            self.assertEqual(len(data["receipts"]),n)
            for k,h in data["pins"].items():
                self.assertEqual(hashlib.sha256((ROOT/k).read_bytes()).hexdigest(),h)
            for arm in data["arms"].values():
                self.assertEqual(arm["zero_trials"]*len(arm["seeds"]),arm["denominator"])
                self.assertEqual(arm["final"],sum(arm["per_checkpoint"]["128"]))

    def test_counterexample(self):
        r={str(k):dict(initial="x",schedule="p",final="same",trace=["a","b"],state={"rng":"seed"})for k in range(24)}
        alt=json.loads(json.dumps(r))
        alt["1"]["trace"][1]="c"
        alt["1"]["state"]["rng"]="moved"
        self.assertEqual(b.compare_states(r,alt),[dict(seed="1",fields=[],first_log_diff=2,state=["rng"])])
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            plan=b.graph(p)
            b.write(p/"plan.json",plan)
            b.write(p/"lanes-complete.json",dict(plan=b.sha(p/"plan.json"),states={x["id"]:"done"for x in plan["tasks"]}))
            for i in (1,2):
                for k,v in dict(B0=1.,B1=4.,B1repeat=4.1,v3w24=5.,v3w12=6.).items():
                    b.write(p/"receipts"/f"u{i}-{k}.json",dict(states=alt if k=="v3w12" else r,decisions_s=v))
            # This fixture has no mixed training data. Production comparison imports Torch/MuJoCo.
            from types import SimpleNamespace
            stub=SimpleNamespace(compare=lambda *_:self.fail("fixture has no replay files"))
            with patch.dict(sys.modules,{"tools.rf_cross_pool":stub}):
                b.report(p)
            out=read(p/"report.json")
            self.assertAlmostEqual(out["increments"]["v3w24"]["mean_growth_pct"],25.)
            self.assertNotIn("v3w12",out["increments"])
            self.assertIsNone(out["B3_over_B1"])

    @unittest.skipIf(os.name=="nt","Linux queue")
    def test_no_co_timing(self):
        from tools.rf_lanes import Graph
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"cross22/bench"
            b.write(p/"plan.json",b.graph(p))
            g=Graph(p/"plan.json")
            ready,why=g.settle()
            self.assertEqual(g.choose(ready,why),[])
            b.write(p.parent.parent/"next22/device/lanes-complete.json",dict(plan=b.PRIOR))
            with patch("tools.rf_lanes.foreign",return_value=True):self.assertEqual(g.choose(ready,why),[])
            with patch("tools.rf_lanes.foreign",return_value=False):self.assertEqual(g.choose(ready,why),["u1-B0"])
            self.assertTrue(all("{"not in g.fill(s) for x in g.tasks.values()for s in x["run"]))
