"""Outcome and ablation bookkeeping. Only the public JSON files are needed."""
import unittest
from tools.rf_quality_report import BASE,digest,load,ROOT,STARTS,SEEDS,STEPS,TEST,DEV,QUOTA,AXES


class Checks(unittest.TestCase):
    def test_scales(self):
        r=load(BASE/"scale.json")
        self.assertEqual(r["source"],digest(ROOT/"tools/rf_quality_scale.py"))
        self.assertEqual(set(r["panels"]),set(load(BASE/"probe.json")["records"]))
        for rows in r["panels"].values():
            self.assertEqual([v["past"] for v in rows],list(STARTS[:-1]))
            self.assertEqual([v["start"] for v in rows],list(STARTS[1:]))
            for a,b in zip(rows,rows[1:]):self.assertEqual(a["sigma_now"],b["sigma_lag"])
            for v in rows:
                self.assertGreater(v["sigma_lag"],0.)
                self.assertAlmostEqual(v["inv_sigma"]*v["sigma_lag"],1.,places=11)
        for x in load(BASE/"measures.json")["axes"].values():
            self.assertEqual(len(x["metrics"]),8)
            self.assertTrue(all(0<=b["recall_risk_top_quarter"]<=1 for b in x["metrics"].values()))

    def test_interventions(self):
        for label,summary,n in (("train","interventions",8),("late","late-summary",4)):
            index=load(BASE/(label+".json"))
            self.assertEqual(index["failed"],[])
            self.assertEqual(len(index["records"]),n*26)
            report=load(BASE/(summary+".json"))
            for k in AXES:
                arms=report["results"][k]["methods"]
                for m in QUOTA:
                    arm=arms[m]
                    self.assertEqual(arm["n"],n)
                    self.assertEqual(arm["opportunities"],30*n)
                    self.assertEqual(arm["all_worlds"],36*n)
                    self.assertEqual(arm["fine"],128*256)
                    self.assertEqual(arm["passed"],sum(arm["by_start"].values()))
                    self.assertEqual(arm["first_failure"].get("passed",0),arm["passed"])
                    self.assertEqual(sum(arm["first_failure"].values()),30*n)
                    self.assertEqual(arm["physics_per_branch"],(32000 if k=="L" else 51200)*(32 if n==8 else 64))
                self.assertEqual(arms["reserve"]["histogram"],arms["matched"]["histogram"])
                for v in report["indicators"][k].values():
                    self.assertLessEqual(v["right"]+v["tied"]+v["wrong"],n*36)
                    self.assertTrue(0<=v["rate"]<=1)

    def test_ordered_scores(self):
        r=load(BASE/"forecast.json")
        self.assertEqual(r["primary"],"384-512")
        self.assertEqual(len(r["train"]),24)
        self.assertEqual(len(r["test"]),32)
        self.assertFalse({k for k,s in r["test"]}&{k for k,s in r["train"]})
        self.assertEqual({s for k,s in r["test"]},set(TEST))
        self.assertEqual({s for k,s in r["train"]},set(DEV))
        for k,v in r["results"].items():
            lo,hi=map(int,k.split("-"))
            self.assertLess(lo,hi)
            self.assertIn(lo,STEPS)
            for key in ("success","fall"):
                for rule,z in v[key]["prediction"].items():
                    actual=v[key]["truth"]
                    self.assertEqual(len(actual),len(z))
                    self.assertEqual(len(z),32)
                    self.assertAlmostEqual(sum(abs(a-b) for a,b in zip(actual,z))/32,v[key]["stats"][rule]["mae"])

    def test_old_campaign(self):
        s=load(ROOT/"data/stages/learning.json")
        self.assertEqual(s["policies"],112)
        self.assertEqual(len(s["groups"]),14)
        self.assertEqual(s["censored"]+sum(g["confirmed"] for g in s["groups"].values()),112)
        for arm,g in s["groups"].items():
            self.assertEqual(len(g["curve"]),8)
            self.assertLessEqual(g["confirmed"],g["passed_once"])
            self.assertLessEqual(g["passed_end_pair"],g["confirmed"])
            self.assertEqual(sum(g["failure"].values()),7680)
            for r in g["seeds"].values():
                if r["confirmed"]:
                    self.assertEqual(r["confirmed"],r["first"]+64)
                    self.assertIn(r["first"],r["hits"])
                    self.assertIn(r["confirmed"],r["hits"])
                    self.assertGreater(r["times_s"][1],r["times_s"][0])


if __name__=="__main__":
    unittest.main()
