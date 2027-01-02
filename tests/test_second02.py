from __future__ import annotations

from unittest.mock import patch
from pathlib import Path
import unittest

from tools import rf_second02 as stage,rf_delivery02 as summary


class FollowUp(unittest.TestCase):
    def table(self):
        keys=set((*summary.BASELINE,*summary.FIXED,*summary.SIMPLE,*summary.METHODS))
        raw={k:dict(available=True,accepted=True) for k in keys}
        rows={k:dict(time_s=5000+i,at_least_15pct=False,vs_simple=1.,vs_B1=2.)
              for i,k in enumerate(sorted(keys))}
        return dict(complete_baselines=True,screens=dict(cold=dict(methods=rows))),raw

    def test_only_positive_evidence(self):
        screen,raw=self.table()
        self.assertFalse(stage.select(screen,raw)["eligible"])
        def choose(key,s=3000):
            screen["screens"]["cold"]["methods"][key].update(time_s=s,at_least_15pct=True,vs_simple=1.4)
        choose("price02/priced")
        self.assertFalse(stage.select(screen,{**raw,"price02/priced":dict(quota_histogram={"128":100})})["eligible"])
        raw["price02/priced"]["quota_histogram"]={"256":50}
        self.assertEqual(stage.select(screen,raw)["chosen"],"price02/priced")
        choose("tempo02/signed",2800)
        winner=stage.select(screen,raw)
        self.assertEqual(winner["rule"],dict(engine="online",selector="signed",interval=8))
        self.assertEqual(winner["random"],"tempo02/random")
        self.assertNotEqual(winner["simple"],winner["random"])
        raw["fixed02/low"]["accepted"]=False
        self.assertFalse(stage.select(screen,raw)["eligible"])
        self.assertFalse(stage.select(dict(complete_baselines=False),{})["eligible"])

    def test_challenges(self):
        self.assertTrue(set(stage.SUBJECTS).isdisjoint(stage.old.NEW[1]))
        for cohort in stage.CHAIN:
            tasks=stage.design(cohort,("prior","xx"),"ref")
            self.assertEqual(list(tasks)[0],"admit")
            self.assertEqual(tasks["admit"]["hold"][2],"xx")
            earlier=set()
            for k,j in tasks.items():
                self.assertTrue(set(j.get("after",[])+j.get("needs",[]))<=earlier)
                if j["kind"] in ("train","pilot","v3"):
                    self.assertEqual(j["seeds"],list(stage.SUBJECTS))
                    self.assertIn("admit" if j["kind"]=="v3" else "compile",j["needs"])
                if cohort=="system02" and j["kind"]=="train" and k!="direct":
                    self.assertIn("direct-report",j["needs"])
                if j["kind"]=="judge":
                    self.assertEqual(j["python"],"py40")
                earlier.add(k)

    def test_reuse_routed_families(self):
        for k in summary.METHODS:
            z=stage.describe(k)
            self.assertIn(z["engine"],("online","probe","price"))
            self.assertIn(z["interval"],(8,32))
            self.assertIn(z["selector"],("signed","paired","guarded","stable","value","priced"))

    def test_fixed_path_and_receipt_agree(self):
        root=Path("checked")
        def fake_worker(batch,folder,j):
            self.assertEqual(j["config"],"periodic")
            r=stage.fixed.receipt(batch,"p1-periodic")
            v=stage.fixed.b.relay.tracefile(batch/"runs/p1-periodic",r)
            self.assertEqual(v,(batch/"runs/p1-fixed","p1-fixed"))
            return dict(eligible=True)
        with patch.object(stage,"receipt",lambda d,k:dict(id=k)), \
                patch.object(stage.fixed.b.relay,"tracefile",lambda path,row:(path,row["id"])), \
                patch.object(stage.fixed,"train",fake_worker):
            r=stage.fixed_worker(root,root/"runs/fixed",dict(config="fixed"),"periodic")
            self.assertEqual(r["actual_rule"],"periodic")
