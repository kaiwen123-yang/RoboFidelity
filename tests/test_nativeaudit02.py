import copy
import math
import unittest
from pathlib import Path

from tools import rf_nativeaudit02 as a, rf_forkaudit02 as b


class NativeEvidence(unittest.TestCase):
    def test_complete_hand_age_with_two_replicates(self):
        source=Path(__file__).resolve().parents[1]/"data/review02"
        actual=a.read(source/"hand02-age384.json")
        q=actual["data"]
        self.assertEqual(q["plan"],a.read(source/"hand02.json")["plan"])
        self.assertEqual(q["age"],384)
        self.assertEqual(q["groups"],list(a.study.sim.grip.BLOCKS.values()))
        self.assertEqual(q["denominators"],[64]*3)
        for k,rows in q["roles"].items():
            self.assertEqual(set(rows),{"0","1"})
            for d in rows.values():
                self.assertEqual(set(d),set(a.ROLES))
                self.assertTrue(all(z["steps"]==a.study.rule.steps("hand")*32 for z in d.values()))
        self.assertEqual(actual["summary"]["totals"]["signed"]["32"]["only_angle"],469)
        self.assertEqual(actual["summary"]["pairs"]["signed-vs-random"]["32-success"]["by_draw"],[-9,25])
        try:
            import numpy as np
        except ImportError:
            return
        computed=a.summarize(q)
        self.assertEqual(computed["totals"],actual["summary"]["totals"])
        for k,t in computed["pairs"].items():
            for key,v in t.items():
                target=actual["summary"]["pairs"][k][key]
                self.assertEqual([v["new"],v["removed"]],[target["new"],target["removed"]])
                np.testing.assert_allclose(v["effect"]["interval95"],target["effect"]["interval95"],atol=1.e-10)

    def test_only_supported_signed_angle(self):
        scenes=[]
        for p in a.study.PANELS:
            raw=dict(qualified=[True]*32,drop=[False]*32,hold=[10]*32,limited=[False]*32,
                tip_changes=[2]*32,support_yaw=[math.pi]*32,all_yaw=[math.pi]*32)
            raw["support_yaw"][0]=-5.
            raw["support_yaw"][1]=.2
            raw["hold"][1]=9
            raw["qualified"][:2]=[False,False]
            scenes.append(dict(scenario=p,task="spin",judge_ms=1.,per_case=raw,success=30,drop=0,limit=0))
        bits,entry=a.hand_masks(scenes)
        self.assertEqual([z.bit_count() for z in bits],[60,0,0])
        self.assertEqual(entry,{0:60,8:2,10:2})
        bad=copy.deepcopy(scenes)
        bad[0]["per_case"]["qualified"][0]=True
        with self.assertRaises(ValueError):
            a.hand_masks(bad)

    def test_preserve_the_two_causal_draws(self):
        row=dict(choices={k:dict(success=38,unsafe=4,actor_error=float(k!="all_high"),reward=1.,
            raw=[dict(result=dict(scenario=p,trials=48,success=19,unsafe=2)) for p in b.study.PANELS])
                for k in b.study.trial.NAMES})
        raw=dict(predicted_bin=2,cases=96,outcomes=[dict(**row,future=f,order=o) for f in (0,1) for o in (0,1)])
        packed=b.compact(raw)
        self.assertEqual(b.expand(packed),raw)
        bad=copy.deepcopy(packed)
        bad["values"][1][0][4]=39
        with self.assertRaises(ValueError):
            b.expand(bad)
        bad=copy.deepcopy(packed)
        bad["values"].pop()
        with self.assertRaises(ValueError):
            b.expand(bad)

    def test_entire_crossed_design_is_recorded(self):
        root=Path(__file__).resolve().parents[1]/"data/review02"
        tables=[b.read(root/(k+"-effects.json")) for k in ("fork02","forkb02")]
        for row in tables:
            self.assertEqual(row["plan"],b.read(root/(row["batch"]+".json"))["plan"])
            self.assertEqual(len(row["cases"]),6)
            for group in row["cases"].values():
                self.assertEqual(len(group),12)
                for z in group.values():
                    self.assertEqual(len(b.expand(z)["outcomes"]),4)
                    self.assertTrue(all(len(x)==7 for x in z["values"]))
        try:
            import numpy as np
        except ImportError:
            return
        merged=b.combine(tables)
        reference=b.read(root/"fork-effects-2.json")
        for name,d in merged["arms"].items():
            self.assertEqual(d["identities"],24)
            self.assertEqual(d["decisions"],96)
            for k in ("tied_first","equal_success_four"):
                self.assertEqual(d[k],reference["arms"][name][k])
            for key in ("repeat/success/same","repeat/success/both_new","components/success/repeatable"):
                v=d["metrics"][key]
                ref=reference["arms"][name]["metrics"][key]
                self.assertAlmostEqual(v["estimate"],ref["estimate"])
                np.testing.assert_allclose(v["interval95"],ref["interval95"],atol=1e-9)
        with self.assertRaises(ValueError):
            b.combine([tables[0],tables[0]])
