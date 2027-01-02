from __future__ import annotations

from unittest.mock import patch
from pathlib import Path
import tempfile
import unittest

from tools import rf_second02 as stage,rf_delivery02 as summary,rf_verifyb02 as follow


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
                    if j["kind"]=="v3":
                        self.assertEqual(j["anchor"],stage.CHAIN[0])
                if cohort=="btest02" and j["kind"]=="train" and k!="direct":
                    self.assertIn("direct-report",j["needs"])
                if j["kind"]=="judge":
                    self.assertEqual(j["python"],"py40")
                earlier.add(k)

    def test_admission_and_separate_terminal_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            origin=base/"recount02"
            stage.write(origin/"plan.json",{"name":"original"})
            fp=stage.sha(origin/"plan.json")
            stage.write(origin/"registration.json",dict(plan=fp))
            stage.write(origin/"lanes-complete.json",dict(plan=fp,states={"report":"done"}))
            scores,raw=self.table()
            scores["screens"]["cold"]["methods"]["tempo02/signed"].update(
                at_least_15pct=True,vs_simple=1.4,time_s=3200.)
            stage.write(origin/"receipts/report.json",dict(id="report",plan=fp,eligible=True,
                        summary=scores,all_methods=raw))
            root=base/stage.CHAIN[0]
            job=stage.design(root.name,(origin.name,fp))["admit"]
            with self.assertRaisesRegex(ValueError,"terminal and plan"):
                stage.measure(root,root/"runs/admit",job)
            with patch.object(stage,"VERDICT",fp):
                result=stage.measure(root,root/"runs/admit",job)
                self.assertTrue(result["eligible"])
                self.assertEqual(result["chosen"],"tempo02/signed")
                self.assertEqual(result["origin"],stage.sha(origin/"receipts/report.json"))
                stage.write(origin/"lanes-complete.json",dict(plan=fp,states={"report":"negative"}))
                self.assertFalse(stage.measure(root,root/"runs/admit",job)["eligible"])
            def mock_v3(path,folder,j):
                self.assertEqual(stage.old.source(2),stage.CHAIN[0])
                self.assertEqual(stage.online.control.source(2),stage.CHAIN[0])
                return j["kind"]
            before=stage.old.source
            with patch.object(stage.old,"measure",mock_v3):
                self.assertEqual(stage.measure(root,root/"runs/V24",dict(kind="v3")),"v3")
            self.assertIs(stage.old.source,before)

    def test_decline_never_produces_a_measurement(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            for k in stage.CHAIN:
                stage.write(base/k/"plan.json",dict(batch=k))
                fp=stage.sha(base/k/"plan.json")
                stage.write(base/k/"registration.json",dict(plan=fp))
                stage.write(base/k/"lanes-complete.json",dict(plan=fp,states={"admit":"negative"}))
                stage.write(base/k/"receipts/admit.json",dict(plan=fp,reason="missing controls"))
            reader=base/"beval02"
            jobs=follow.jobs(reader)
            stage.write(reader/"plan.json",dict(jobs=jobs))
            fp=stage.sha(reader/"plan.json")
            for k,j in jobs.items():
                result=follow.measure(reader,reader/"runs"/k,j)
                stage.write(reader/f"receipts/{k}.json",dict(**result,id=k,plan=fp,job=j))
                stage.write(reader/f"state/{k}.json",dict(state="done" if result["eligible"] else "negative"))
            self.assertEqual(len(result["skipped"]),len(stage.CHAIN))
            self.assertEqual(result["methods"],{})
            self.assertFalse(result["eligible"])
            self.assertIsNone(result["formal_speedup"])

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
