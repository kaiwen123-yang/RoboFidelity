"""Frozen policy sensitivity checks. No simulation or GPU."""
import unittest

from tools import rf_time_quality as audit


class TestTimeQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = audit.load(audit.ref.BASE/"summary.json")
        cls.result = audit.analyze()

    def test_recompute_pairs(self):
        self.assertEqual(audit.load(audit.BASE/"summary.json"),self.result)
        self.assertEqual(set(self.result["comparisons"]),{*audit.MODES,"periodic_to_clustered"})
        for setting,comparison in self.result["comparisons"].items():
            left,right = (("periodic","clustered") if setting=="periodic_to_clustered"
                          else ("base",setting))
            self.assertEqual(set(comparison["actors"]),set(audit.ACTORS))
            for train,part in comparison["by_training"].items():
                for k,counts in part["events"].items():
                    self.assertEqual(counts["left"]-counts["off"]+counts["on"],counts["right"])
                    self.assertEqual(counts["changed"],counts["off"]+counts["on"])
                    self.assertLessEqual(counts["changed"],1920)
                    if k in audit.MEASURES:
                        self.assertEqual(counts["left"],self.result["totals"][left][train]["stops"][k])
                        self.assertEqual(counts["right"],self.result["totals"][right][train]["stops"][k])
                strict=part["events"]["exchange_joint"]
                diff=part["strict_delta_pp"]
                self.assertEqual(diff["up"]+diff["down"]+diff["tied"],6)
                self.assertAlmostEqual(diff["mean"],100*(strict["right"]-strict["left"])/1920)

    def test_exact_schedule_and_substeps(self):
        for mode,head,tail,substeps in (("base",592,8,60000),("periodic",148,2,37500),
                                       ("clustered",148,4,37600),("low",0,0,30000)):
            b=self.result["budgets"][mode]
            self.assertEqual((b["first_592_fine"],b["last_8_fine"]),(head,tail))
            self.assertEqual(b["time_us"],12000000)
            self.assertEqual(b["first_592_steps"]+b["last_8_steps"],substeps)
            self.assertEqual(b["world_steps"],substeps)
            self.assertEqual(b["actor_steps"],384*substeps)
            self.assertEqual(b["total_steps"],4608*substeps)
            if mode!="base":
                self.assertEqual([s[0] for s in b["clocks"]],[32,600])
                self.assertEqual(b["clocks"][-1][1],sum(
                    r["all384"]["completed"] for r in self.result["totals"][mode].values()))

    def test_reject_altered_budget_or_clock(self):
        r=audit.load(audit.BASE/"periodic/summary.json")
        for field,value in (("physics_steps_per_world",60000),("fine_indices",r["fine_indices"][1:]),
                            ("clocks",[[32,4608,.03],r["clocks"][1]])):
            with self.assertRaises(ValueError):
                audit.verify_schedule(dict(r,**{field:value}),"periodic",self.ref)
        lane=r["actors"][0]
        name=lane["name"]+".json"
        old=audit.load(audit.ref.BASE/name)
        row=audit.load(audit.BASE/"periodic"/name)
        budget=audit.schedule("periodic")
        row["physics_steps_including_excluded_tail"]=23040000
        with self.assertRaisesRegex(ValueError,"lane substeps"):
            audit.verify_trial(row,lane,old,"periodic",budget)

    def test_tail_and_first_failures(self):
        for mode,rows in self.result["stop_tail"].items():
            self.assertEqual(set(rows),set(audit.ACTORS))
            for name,r in rows.items():
                self.assertEqual(r["full592"]-r["lost_completion_last8"],r["full600"])
                self.assertLessEqual(r["fall_first592"]+r["full592"],320)
                self.assertLessEqual(r["fall_last8"],r["lost_completion_last8"])
                self.assertLessEqual(r["strict592_upper"],r["full592"])
                self.assertEqual(r["strict600"]+r["lost_completion_last8"],r["strict592_upper"])
        for k,rows in self.result["comparisons"].items():
            for name,v in rows["actors"].items():
                self.assertEqual(v["endpoint"]["first_changed"],
                                 v["endpoint"]["earlier"]+v["endpoint"]["later"])
                self.assertGreaterEqual(v["endpoint"]["first_changed"],v["events"]["full"]["changed"])

    def test_boundary_notation(self):
        r=dict(strict=0,cases=dict(first=[591,592,599,600],reason=[1,1,1,0],full=[0,0,0,1]),
               stops=dict(fall=3),all384=dict(fall=5))
        self.assertEqual(audit.tail(r),dict(fall_first592=1,fall_last8=2,full592=3,full600=1,
                                            lost_completion_last8=2,strict600=0,strict592_upper=2,
                                            nonstop_fall600=2))
