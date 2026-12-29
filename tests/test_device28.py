from itertools import product
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tools import rf_device28 as dev


class Controls(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(set(dev.GRID.values()),set(product(
            ("fixed","shuffle"),("generic","coarse"),("direct","dynamic"))))
        for name,space in dev.SETS.items():
            plan=dev.design(name)
            seen=set()
            for key,j in plan.items():
                self.assertTrue(set(j.get("needs",[])+j.get("after",[]))<=seen)
                seen.add(key)
            self.assertEqual([k for k in plan if k.startswith("p1-")],["p1-"+s for s in space])
            self.assertEqual([k for k in plan if k.startswith("p2-")],["p2-"+s for s in reversed(space)])
            for key in dev.LONG[name]:
                train=plan[key]
                self.assertEqual(len(set(train["seeds"])),24)
                self.assertIn("gate-"+key,train["needs"])
                self.assertEqual(train["updates"],512)
                self.assertEqual(train["python"]=="py40",key=="stack40")
                if train["path"]=="coarse":
                    self.assertTrue(any(k.startswith("guard-") for k in train["needs"]))
                needs=plan[key+"-report"]["needs"][1:]
                self.assertEqual([plan[k]["step"] for k in needs],list(range(64,513,64)))
                self.assertTrue(all(plan[k]["python"]=="py40" for k in needs))

    def test_block_drift_but_keep_unrelated_controls(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/"layout28"
            dev.write(root/"plan.json",{})
            for key,j in dev.design(root.name).items():
                if j["kind"]=="pilot":
                    dev.write(root/f"state/{key}.json",dict(state="failed" if key=="p2-price-waves" else "done"))
                    dev.write(root/f"receipts/{key}.json",dict(plan=dev.sha(root/"plan.json")))
            with patch.object(dev.b,"compare",return_value={"eligible":True}):
                self.assertFalse(dev.gate(root,dict(config="price-direct"))["eligible"])
                self.assertTrue(dev.gate(root,dict(config="constant-direct"))["eligible"])
            with patch.object(dev.b,"compare",return_value={"eligible":False}):
                self.assertFalse(dev.gate(root,dict(config="constant-direct"))["eligible"])

    def test_reports_read_pinned_baseline_even_when_empty(self):
        # The old summary crashed before examining its missing arms.
        with tempfile.TemporaryDirectory() as tmp:
            for name in dev.LONG:
                d=Path(tmp)/name
                dev.write(d/"plan.json",{})
                r=dev.aggregate(d,{"after":[]})
                self.assertFalse(r["eligible"])
                self.assertEqual(r["measured"],{})
                self.assertIsNone(r["formal_speedup"])

    def test_quality(self):
        base=dict(n=6,t6=3891.,fall=3019,strict=18238,joint_limit=0,nonfinite=0)
        self.assertEqual(dev.quality(base,dict(base,strict=17778))["failed"],[])
        for k,v in dict(strict=17777,n=5,t6=None,fall=3020,joint_limit=1,nonfinite=1).items():
            r=dev.quality(base,dict(base,**{k:v}))
            self.assertTrue(r["failed"])
            self.assertIsNone(r["formal_speedup"])

    def test_recovery_schedule(self):
        from tools import rf_recovery28 as r
        p=r.design(r.cause.design())
        self.assertEqual(p["build-py40"]["hold"],r.wait("multi28"))
        self.assertEqual(p["report"]["hold"],r.wait("cause28"))
        switches=[v for v in p.values() if v["kind"]=="switch"]
        self.assertEqual(len(switches),576)
        for row in switches:
            self.assertEqual(row["needs"],["build-py40"])
            self.assertEqual((row["arm"],row["second"]),r.SWITCH[row["label"]])
            self.assertEqual(sum(k=="high" for k in r.SWITCH[row["label"]]),1)
            self.assertEqual(row["updates"],64)

    def test_active_fingerprints(self):
        base=Path(__file__).resolve().parents[1]
        current=dev.read(base/"config/acceleration.json")["current"]
        cfg=current["execution_20261228"]
        def reg(name):
            return dev.read(base/f"data/review{name[-2:]}/{name}.json")
        parent="dense27"
        for k in cfg["gpu_order"]:
            self.assertEqual(reg(k)["gpu_after"],[f"../{parent}/lanes-complete.json#plan","==",reg(parent)["plan"]])
            if k in dev.SETS:
                self.assertEqual(reg(k)["jobs"],dev.design(k))
            parent=k
        self.assertEqual(sum(cfg["cpu_parallel"].values()),20)
        for k,n in cfg["cpu_parallel"].items():
            self.assertEqual(reg(k)["cpu_capacity"],n)
        for k,v in cfg["cpu_next"].items():
            self.assertEqual(reg(v)["cpu_capacity"],reg(k)["cpu_capacity"])
            self.assertEqual(reg(v)["jobs"]["build-py40"]["hold"],[f"../{k}/lanes-complete.json#plan","==",reg(k)["plan"]])
            self.assertEqual(reg(v)["jobs"]["report"]["hold"][-1],reg("cause28")["plan"])
