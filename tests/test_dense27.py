"""Control comparison after the original training and judge queue has returned the card."""
import unittest
from importlib.util import find_spec
from tools import rf_dense27 as d, rf_anchor27 as a


class Dense(unittest.TestCase):
    def test_direct_implementation(self):
        plan=d.design()
        self.assertEqual(len(plan),11)
        self.assertEqual(plan[d.MODE]["waves"],[[list(a.IDS)]])
        self.assertEqual(plan[d.MODE]["anchor"],"b2-v8")
        self.assertEqual(plan[d.MODE]["target"],6)
        self.assertEqual([j["step"] for j in plan.values() if j["kind"]=="judge"],list(range(64,513,64)))
        self.assertEqual(plan["report"]["after"],list(plan)[:-1])
        self.assertEqual(d.PRIOR,d.read(a.ROOT/"data/review27/twin27.json")["plan"])

    def test_missing_is_not_a_speedup(self):
        cases={k:dict(available=False) for k in (*d.PEERS,d.MODE)}
        rows=d.comparisons(cases)
        self.assertTrue(all(x["speed_credit"] is None for x in rows.values()))
        self.assertEqual(len(rows),5)
        self.assertIn("NA",d.table(cases,rows))
        self.assertIn("V24_to_joint",rows)
        self.assertNotIn("B2_to_joint",rows)

    def test_same_cohort_delivery_receipt(self):
        evidence=d.read(a.ROOT/"data/review28/v24.json")
        cases=evidence["cases"]
        self.assertEqual(evidence["source"],d.read(a.ROOT/"data/review27/dense27.json")["plan"])
        # The clean offline workflow has only the standard library.
        for name,entry in evidence["comparisons"].items():
            akey,bkey=name.split("_to_")
            x,y=cases[akey],cases[bkey]
            for score in (x,y):
                self.assertEqual(sum(v[0] for v in score["by_id"].values()),score["control"]["strict"])
                self.assertEqual(sum(v[1] for v in score["by_id"].values()),score["control"]["fall"])
            strict=y["control"]["strict"]-x["control"]["strict"]
            falls=y["control"]["fall"]-x["control"]["fall"]
            self.assertAlmostEqual(entry["per_id"]["strict_pp"]["estimate"],100*strict/23040)
            self.assertAlmostEqual(entry["per_id"]["falls_pp"]["estimate"],100*falls/27648)
            ok=(100*strict>=-2*23040 and falls<=0 and y["n"]>=x["n"]
                and y["control"]["joint_limit"]==y["control"]["nonfinite"]==0
                and x["reproducible"] and y["reproducible"] and x["t6"] and y["t6"])
            self.assertEqual(entry["speed_credit"],x["t6"]/y["t6"] if ok else None)
        self.assertEqual(set(evidence["raw_sha256"]),{f"V24-u{s}" for s in d.STEPS})
        self.assertEqual({k:cases[k] for k in d.PEERS},d.read(a.ROOT/"data/review28/delivery.json")["cases"])
        ref=cases["B1"]
        new=cases["V24"]
        self.assertEqual(new["by_id"],ref["by_id"])
        self.assertEqual(new["details"]["matched"],576)
        for key in (new,ref):
            hits=sorted(v[1] for v in key["confirmed"].values())
            self.assertEqual(key["t6"],hits[5] if len(hits)>=6 else None)
            self.assertEqual(key["n"],len(hits))
            self.assertEqual(key["work"],24*512*512*32)
        self.assertEqual({k:v[0] for k,v in ref["confirmed"].items()},
                         {k:v[0] for k,v in new["confirmed"].items()})
        self.assertIsNone(evidence["comparisons"]["V24_to_joint"]["speed_credit"])

    @unittest.skipUnless(find_spec("numpy"),"NumPy bootstrap")
    def test_v24_bootstrap_intervals(self):
        evidence=d.read(a.ROOT/"data/review28/v24.json")
        self.assertEqual(d.comparisons(evidence["cases"]),evidence["comparisons"])
