"""Offline tests for the revised plan and actual device receipts, standard library only."""
from pathlib import Path
import hashlib
import json
import os
import unittest
from robofidelity import next22 as reg
from tools import rf_next22 as plan,rf_bias22 as cpu
from robofidelity import cost_plan

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/next22"


def load(p):
    return json.loads(p.read_bytes())


class Handoff(unittest.TestCase):
    def test_boundaries(self):
        p=plan.graph(Path("/root/next22"))
        self.assertIsNone(p["deadline"])
        self.assertFalse(p["long"])
        self.assertEqual(p["gpu_after"],["../handoff/ready.json#ready","==",True])
        self.assertEqual(len(p["jobs"]),112)
        seen=set()
        for x in p["tasks"]:
            self.assertTrue(set(x["needs"])<=seen)
            self.assertTrue(x["alone"])
            self.assertNotIn(x["id"],seen)
            seen.add(x["id"])
            job=p["jobs"][x["id"]]
            self.assertLessEqual(job.get("updates",0),128)
            if job["kind"]=="judge":
                self.assertEqual(x["hold"],["../gates/r2.json#frozen","==",True])
                self.assertEqual(job["python"],"py40")
        self.assertEqual(len({x["done"]for x in p["tasks"]}),112)
        self.assertEqual(len([x for x in p["tasks"]if x["stage"]=="E12"]),52)
        self.assertEqual(len([x for x in p["tasks"]if x["stage"]=="R1"]),26)
        self.assertEqual(len(cpu.build(None)["tasks"]),98)

    def test_balanced(self):
        p=plan.graph(Path("/root/next22"))
        a,b=[[x["id"][3:] for x in p["tasks"] if x["id"].startswith("b"+str(i)+"-")] for i in (1,2)]
        self.assertEqual(a,b[::-1])
        seen=[]
        for i in (1,2):
            rows=[p["jobs"][f"b{i}-{k}"] for k in a]
            self.assertTrue(all(v["seeds"]==rows[0]["seeds"] for v in rows))
            self.assertTrue(all(v["width"]==8 and v["updates"]==128 for v in rows))
            seen.extend(rows[0]["seeds"])
        self.assertEqual(len(set(seen)),16)
        self.assertIn("--soft-ms",reg.args("soft10"))
        self.assertIn("--reverse-order",reg.args("shuffle"))
        self.assertNotEqual(reg.args("e02"),reg.args("n02"))

    def test_thresholds(self):
        self.assertEqual(reg.decision(([.95,.9,.8,0],[1.,1.1,1.,.08]),True),"supported")
        self.assertEqual(reg.decision(([.98,.1,1.,0],[1.,.2,1.,.02]),True),"adverse")
        self.assertEqual(reg.decision(([.8,.6,.9,.09],[1.,1.,1.4,.2]),True),"unresolved")
        self.assertEqual(reg.decision(([.95,.9,.8,0],[1.,1.,1.,.01]),False),"unresolved")

    def test_device(self):
        bridge=load(DATA/"bridge.json")
        self.assertEqual(bridge["signals"],168)
        self.assertEqual(bridge["judge"],hashlib.sha256((ROOT/"tools/rf_six_evaluate.py").read_bytes()).hexdigest())
        self.assertTrue(bridge["passed"])
        self.assertEqual(bridge["differences"],0)
        self.assertEqual(bridge["measured"],load(DATA/"judge.json")["raw"])
        for k in ("state02","state10"):
            z=load(DATA/(k+".json"))
            self.assertTrue(z["passed"] and all(z["equal"].values()))
            for v in z["states"].values():self.assertEqual(v,z["states"]["first"])
        a=load(DATA/"private.json")
        for k,h in a["sources"].items():self.assertEqual(h,hashlib.sha256((ROOT/k).read_bytes()).hexdigest())
        self.assertTrue(a["passed"] and a["private"]["repeat"] and not a["timed"])
        self.assertFalse(a["private"]["mismatches"])
        self.assertEqual(a["private"]["worlds"],4096)
        before,after=[load(DATA/("paired"+k+".json"))for k in ("40","42")]
        probes=load(DATA/"registration.json")["probes"]
        self.assertEqual(before["run"],probes["paired40"]["run"])
        self.assertEqual(after["run"],probes["paired42"]["run"])
        self.assertFalse(probes["paired40"]["single_kernel_solve"])
        self.assertTrue(probes["paired42"]["single_kernel_solve"])
        self.assertEqual({s:v["init"]for s,v in before["learners"].items()},
                         {s:v["init"]for s,v in after["learners"].items()})

    def test_cost_selection(self):
        p=ROOT/"data/cost21"
        blocks=[load(p/f"s{i}-audit.json") for i in (1,2)]
        result=cost_plan.select(blocks,load(p/"replay.json"),load(p/"meter.json")["saving_pct"])
        stored=load(p/"selection.json")
        jobs=cost_plan.expand(result)
        self.assertEqual(stored,dict(result,jobs=jobs,order=list(jobs)))
        self.assertEqual(result["winner"],"pair_rn")
        self.assertEqual(len(jobs),22)
        self.assertTrue(all(r["exact"]for b in blocks for r in b["proofs"].values()))

    @unittest.skipIf(os.name=="nt","D54 scheduler")
    def test_blocked_device(self):
        from tools.rf_lanes import Graph
        import tempfile
        with tempfile.TemporaryDirectory() as path:
            root=Path(path)
            p=plan.graph(root)
            (root/"device").mkdir()
            file=root/"device/plan.json"
            file.write_text(json.dumps(p))
            g=Graph(file)
            ready,why=g.settle()
            self.assertIn("contact",ready)
            self.assertEqual(g.choose(ready,why),[])
            self.assertTrue(all("{" not in g.fill(a) for x in p["tasks"] for a in x["run"]))
            (root/"handoff").mkdir()
            (root/"handoff/ready.json").write_text('{"ready":true}')
            from unittest.mock import patch
            with patch("tools.rf_lanes.foreign", return_value=False):
                self.assertEqual(g.choose(ready,why),["contact"])
            with patch("tools.rf_lanes.foreign", return_value=True):
                self.assertFalse(g.choose(ready,why))
