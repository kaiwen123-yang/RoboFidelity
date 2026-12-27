"""Recompute the full-cohort drift and contact summaries and verify the four selected scenes."""
import importlib.util
import json
import unittest

from tools import rf_sceneaudit27 as audit


class Signals(unittest.TestCase):
    def test_panel_completion(self):
        def read(name):
            return json.loads((audit.ROOT/f"data/review27/{name}.json").read_bytes())
        src=read("cross-training")
        d=read("cross-motion")
        self.assertEqual(d["plan"],src["inputs"]["plan"])
        self.assertEqual(d["members"],src["members_sha256"])
        self.assertEqual(d["analysis"],audit.analyze(d))
        self.assertEqual(d["verified_evaluations"],4992)
        from tools.rf_warning27 import warning
        stats=warning(d)
        self.assertEqual([stats["g1"]["additional"][k] for k in ("n","failed","flagged","true_positive")],
                         [956,223,236,214])
        self.assertEqual(stats["g1"]["previous"]["median_lead_ms"],420)
        self.assertEqual(stats["panda"]["additional"]["flagged"],308)
        self.assertEqual(stats["panda"]["previous"]["touched_before_lift_failed"],149)
        self.assertTrue(all(x["passed_despite"]==0 for a in stats.values() for x in a.values()))
        for robot,pairs in d["analysis"].items():
            ref="ankle" if robot=="g1" else "zero"
            for tag,facts in pairs.items():
                rows=src["report"]["results"][robot]["scores"][tag]
                x=rows["exchange"]
                self.assertEqual((facts["cases"],facts["control"],facts["success"],facts["failed"]),
                                 (1152,rows[ref]["success"],x["success"],x["unsafe"]))
                self.assertEqual(facts["lost"],x["comparisons"][ref]["lost"])
                self.assertEqual(facts["gained"],x["comparisons"][ref]["gained"])
                if robot=="g1":
                    for key in ("lost_failure","any_failure"):
                        info=facts[key]
                        for field in ("first_bits","exit_bits","unsafe_bits"):
                            self.assertEqual(sum(info[field].values()),info["n"])
                else:
                    self.assertLessEqual(facts["too_few"],facts["insufficient_streak"])
                    self.assertLessEqual(facts["insufficient_streak"],facts["lost"])
        for r in read("cross-video")["pairs"]:
            i=d["panels"].index(r["panel"])
            for key,item in zip((r["control"],str(r["seed"])),r["pair"],strict=True):
                z=d["records"][r["robot"]][key][i][r["index"]]
                self.assertEqual(z[:2],[item["hold"],item["first_failure"]])
                if r["robot"]=="panda":
                    self.assertEqual(z[2],item["both"])

    @unittest.skipUnless(importlib.util.find_spec("numpy"),"NumPy")
    def test_distinct_first_and_terminal_exit(self):
        import numpy as np
        a=np.tile([.8,1.,0.,0.],(125,1))
        a[28,2]=.04
        a[72:,3]=.25
        a[100:,0]=.3
        self.assertEqual(audit.body(a),[0,100,1,0,28,4,72,8])
        a[22,2]=.5
        with self.assertRaises(ValueError):
            audit.body(a)

    @unittest.skipUnless(importlib.util.find_spec("numpy"),"NumPy")
    def test_contact_streak_not_total(self):
        import numpy as np
        z=np.tile([.17,0.,.005,1.],(80,1))
        z[::5,3]=0
        self.assertEqual(audit.grasp(z),[4,-1,64,1,4,0,0,0,2])
