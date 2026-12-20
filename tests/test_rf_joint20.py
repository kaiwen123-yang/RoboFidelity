"""No accelerator needed. Registration, receipts and fail-closed controls."""
from pathlib import Path
import hashlib
import json
import unittest

from robofidelity import joint20 as study, tail20
from tools import rf_joint_cost as cost
from tools import rf_joint_view as view, rf_joint_width as width

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data/joint20"


def read(k):
    return json.loads((DATA/(k+".json")).read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class JointStudy(unittest.TestCase):
    def test_design(self):
        plan = read("plan")
        self.assertEqual(plan["matrix"],study.matrix())
        self.assertEqual(plan["order"],list(study.matrix()))
        self.assertEqual(plan["points"],list(study.POINTS))
        self.assertEqual(plan["head"],sha(ROOT/"data/speed20/budget/heads.json"))
        self.assertEqual(plan["scan"],sha(DATA/"scan.json"))
        for k,v in plan["files"].items():
            self.assertEqual(v,sha(ROOT/k),k)
        self.assertEqual(read("scan")["solver"],sha(ROOT/"robofidelity/tail20.py"))
        self.assertNotIn("pack128",tail20.MODES)
        stages = []
        for stage in ("p1","p2","f1","f2"):
            cases = [v for k,v in plan["matrix"].items() if k.startswith(stage+"-")]
            ref = set(plan["matrix"][stage+"-gray"]["seeds"])
            self.assertEqual(len(ref),8)
            self.assertTrue(all(set(v["seeds"])<=ref for v in cases))
            self.assertTrue(all(not s&ref for s in stages))
            stages.append(ref)
        self.assertEqual(sum(v["updates"]==512 for v in plan["matrix"].values()),12)
        self.assertEqual(len(plan["matrix"]),30)

    def test_qualification(self):
        for k in ("dev1","dev2"):
            self.assertFalse(read(k)["summary"]["pack128"]["admissible"])
        isolated = read("isolate")["trials"]
        self.assertEqual(isolated["chol"][0]["qacc"][0],25)
        for key in ("line","grad","cone","hessian"):
            self.assertEqual(isolated[key],isolated["fixed"])
        for k in ("quadcheck","stridecheck"):
            data = read(k)
            for mode,v in data["summary"].items():
                self.assertTrue(v["admissible"])
                self.assertTrue(v["event_match"])
                self.assertEqual(v["exact_decisions"],9)
                self.assertTrue(all(r[mode]["final"]==r["fixed"]["final"] for r in data["rates"]))

    def test_remap(self):
        src = "@wp.kernel(module='unique')\ndef kernel(x: int):\n    worldid, tid = wp.tid()\n"
        _,mapped = tail20.adapt(src,"line")
        self.assertIn("rf_slot, tid = wp.tid()",mapped)
        self.assertLess(mapped.index("rf_slot >="),mapped.index("worldid = rf_ids"))
        compile(mapped,"<test>","exec")
        with self.assertRaises(ValueError):
            tail20.adapt(src.replace("worldid","unrecognized"),"line")

    def test_integration(self):
        rows = [read(k) for k in study.SMOKE]
        for r in rows:
            self.assertEqual(r["code"],sha(ROOT/"tools/rf_joint_train.py"))
            self.assertEqual(r["masks"],rows[0]["masks"])
            self.assertEqual(r["substeps"],16051200)
            self.assertEqual(r["mixed"],4)
            for k,row in r["learners"].items():
                ref = rows[0]["learners"][k]
                self.assertEqual(row["init"],ref["init"])
                self.assertEqual(row["counts"],ref["counts"])
                for u in ("1","2"):
                    self.assertEqual(row["checkpoints"][u]["actor"],ref["checkpoints"][u]["actor"])
        self.assertEqual([r["grouped_calls"] for r in rows],[68,68,133])

    def test_eligibility(self):
        verdicts = {k:True for k in study.matrix() if k.startswith("p") and
                    k.split("-")[1] in ("solo","groups","joint","reverse","tail")}
        self.assertTrue(study.promotion(verdicts,[1.04,1.12])["joint"])
        self.assertFalse(study.promotion(verdicts,[1.11,1.12])["joint"])
        verdicts["p2-tail"] = False
        r = study.promotion(verdicts,[.1,.2])
        self.assertFalse(r["joint"])
        self.assertTrue(r["grouping"])
        verdicts.pop("p1-solo")
        with self.assertRaises(ValueError):
            study.promotion(verdicts,[.1,.2])

    def test_no_cherry_picking(self):
        data = {u:{s:dict(attained=(u in (64,192,256,512) if s else u==512),
                       passed=830,fall=4,joint_limit=0,nonfinite=0) for s in range(8)} for u in study.POINTS}
        result = study.endpoints(data)
        self.assertEqual(result["sustained"],7)
        self.assertEqual(result["final_hits"],8)
        self.assertIsNone(result["first_pair"][0])
        self.assertEqual(result["first_pair"][1],256)
        data.pop(64)
        with self.assertRaises(ValueError):
            study.endpoints(data)
        common = dict(result,seeds=list(range(8)),initial={"0":"a"},train_s=90.,total_s=100.)
        blocks = {b:dict(base=common,alt=dict(common,train_s=50.,total_s=80.)) for b in (1,2)}
        self.assertTrue(study.paired(blocks,"alt","base")["screen"])
        blocks[2]["alt"]["total_s"]=91.
        self.assertFalse(study.paired(blocks,"alt","base")["screen"])
        blocks[2]["alt"]["initial"]={}
        with self.assertRaises(ValueError):
            study.paired(blocks,"alt","base")

    def test_cost(self):
        r = cost.analyze()
        self.assertEqual(read("cost"),r)
        self.assertEqual(r["prior_four"]["matched"]["split"],867)
        self.assertEqual(r["prior_four"]["protected"]["split"],76)
        self.assertEqual(r["prior_four"]["period"]["wins"],2)
        self.assertLess(r["eligible"]["4096"]["128"]["active_work_fraction"],.02)
        self.assertGreater(r["eligible"]["4096"]["128"]["logical_slot_reduction"],.45)

    def test_width_and_reconciliation(self):
        x = read("width")
        self.assertEqual(sum(x["prior_calls"].values()),1100)
        self.assertEqual(sum(map(len,x["grid"].values())),33)
        self.assertEqual(x["selection"],"quad1024")
        self.assertLess(x["grid"]["2048"]["quad1024"]["median_pct"],0)
        self.assertLess(x["grid"]["4096"]["quad1024"]["pooled_pct"],1)
        for k in study.SMOKE:
            self.assertEqual(x["sha256"][k],read(k)["trial"])
        trial = json.loads((ROOT/"data/speed20/gpu/r1-protected.json").read_bytes())
        self.assertEqual(width.shape(trial,8),x["profile"]["r1-protected"])
        trial["substeps"] += 1
        with self.assertRaises(ValueError):
            width.shape(trial,8)
        recheck = read("recheck")
        self.assertEqual(recheck["code"],sha(ROOT/"tools/rf_joint_recheck.py"))
        self.assertEqual(recheck["plan"],sha(DATA/"plan.json"))
        self.assertEqual(len(recheck["waves"]),26)
        self.assertTrue(all(v["exact"] for v in recheck["matched"].values()))
        self.assertEqual(view.build(),view.OUT.read_text(encoding="utf8"))
