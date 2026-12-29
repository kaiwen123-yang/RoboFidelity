"""D54 schedule, version boundaries, development evidence and offline rerun."""
import json
from pathlib import Path
import unittest

from tools import rf_alarm29 as gpu, rf_replay29 as replay, rf_turnalarm29 as hand
from robofidelity import alert29 as risk

ROOT=Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT/"data"/"review29"/(name+".json")).read_bytes())


class Signatures(unittest.TestCase):
    def test_plans(self):
        cfg=json.loads((ROOT/"config/acceleration.json").read_bytes())["current"]
        live=cfg["execution_20261229"]
        names=["watch29","pulse29","replay29","triage29","protect29"]
        self.assertEqual(live["gpu_order"][-6:],["confirm29",*names])
        prior="confirm29"
        trainers=exams=0
        for name in names:
            r=read(name)
            p=(replay.design() if name=="replay29" else gpu.design(name,read("watch29")["plan"]))
            self.assertEqual(list(p),r["order"])
            self.assertEqual(p,r["jobs"])
            self.assertEqual(r["gpu_after"],[f"../{prior}/lanes-complete.json#plan","==",read(prior)["plan"]])
            self.assertIsNone(r["deadline"])
            self.assertEqual(r["source"],read("watch29")["source"])
            trainers+=sum(v["kind"]=="train"for v in p.values())
            exams+=sum(v["kind"]=="judge"for v in p.values())
            prior=name
        self.assertEqual((trainers,exams),(25,200))
        self.assertEqual(live["cpu_next"]["finger29"],"turnalarm29")
        handreg=read("turnalarm29")
        self.assertIsNone(handreg["deadline"])
        self.assertEqual(handreg["cpu_capacity"],read("finger29")["cpu_capacity"])
        self.assertEqual(handreg["order"],list(hand.design()))
        for k,j in hand.design().items():
            actual=dict(handreg["jobs"][k])
            if j["kind"]=="state":
                self.assertIn(j["seed"],hand.sim.grip.BLOCKS[actual.pop("group")])
                for f in ("prior","parent","actor"):
                    self.assertEqual(len(actual.pop(f)),64)
            self.assertEqual(j,actual)

    def test_empirical_limit(self):
        e=read("early-warning")
        x=e["coverage"]["offline"]
        a,b=x["controls"],x["treatment"]
        cap=sum(max(0,v[0]-u[0]) for u,v in zip(a,b,strict=True))
        self.assertEqual(cap,893)
        self.assertEqual(17778-sum(v[0]for v in a)-cap,566)
        self.assertEqual(e["latest"]["insured"]["strict"],13846)
        self.assertIsNone(e["latest"]["insured"]["t6"])
        self.assertIsNone(e["formal_speedup"])
        for name in ("risk","safe","opposite","gain"):
            pairs=[(i,j) for s,i,j in zip(x["ids"],a,b,strict=True)if x["flags"][str(s)][name]]
            self.assertEqual(x[name]["triggered"],len(pairs))
            self.assertEqual(x[name]["change"],[sum(j[k]-i[k] for i,j in pairs)for k in range(2)])

    def test_warning_scores(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy")
        for name,z in read("early-warning")["cpu"].items():
            ids=z["ids"]
            a={s:z["records"][str(s)]for s in ids}
            x={s:a[s]["x"] for s in ids}
            y={s:risk.outcomes(a[s]["mid"] if name.startswith("go") else a[s]["end"][0],a[s]["end"]) for s in ids}
            pred=risk.assess(ids,risk.fit_block(ids,x,y),x,y)
            for field in ("events","tp","fp","missed","tn"):
                self.assertEqual(z["events"]["failure"][field],pred["failure"][field])
            for s in ids:
                np.testing.assert_allclose(pred["by_id"][str(s)]["predicted"],z["events"]["by_id"][str(s)]["predicted"],atol=1e-8)
