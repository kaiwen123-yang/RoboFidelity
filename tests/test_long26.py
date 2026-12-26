from pathlib import Path
import unittest
from tools import rf_long26 as g
from tools.rf_pool import read


class Long(unittest.TestCase):
    def test_groups(self):
        d=g.design()
        self.assertEqual(len(d),40)
        a=[(k,r)for k,r in d.items() if r["kind"]=="train"]
        self.assertEqual([r["dt"] for _,r in a],[.2,.4,.4,.2])
        old=read(Path(__file__).resolve().parents[1]/"data/long23/registration.json")
        for k,r in a:
            self.assertEqual(old["cohorts"][r["anchor"]]["seeds"],r["seeds"])
            self.assertEqual(len(set(r["seeds"])),24)
            scores=[d[f"{k}-u{u}"] for u in g.STEPS]
            self.assertEqual([v["step"] for v in scores],list(range(64,513,64)))
            self.assertTrue(all(v["needs"]==[k] and v["python"]=="py40" for v in scores))
            self.assertEqual(len(d[k+"-report"]["needs"]),9)
        self.assertTrue(set(a[0][1]["seeds"]).isdisjoint(a[-1][1]["seeds"]))

    def test_whole_row(self):
        x=dict(actor="a",method="m",checkpoint="c",mask="11")
        self.assertEqual(g.normalized(x),g.normalized(dict(x,method="variant",checkpoint="z")))
        for k in ("actor","mask"):
            self.assertNotEqual(g.normalized(x),g.normalized(dict(x,**{k:"changed"})))
