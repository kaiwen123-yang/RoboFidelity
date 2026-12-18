"""Behavior evidence checks, including unit conversion and the no-lookahead record."""
import importlib.util
import unittest
from pathlib import Path
import os
import tempfile

from tools.rf_behavior_audit import POINTS
from tools.rf_behavior_receipt import view,reconcile
from tools.rf_behavior_review import paired
from tools.rf_world_state import digest,load,save
from robofidelity.behavior import ARMS,substeps

BASE=Path(__file__).resolve().parents[1]/"data/behavior"


class ReceiptTest(unittest.TestCase):
    def test_full_clocks(self):
        for arm in ARMS:
            unit=substeps(arm,1)
            seq=[unit*i for i in range(1,513)]
            self.assertEqual(reconcile(arm,unit,seq),substeps(arm,512))
            with self.assertRaises(ValueError):reconcile(arm,unit,seq[:-1])
            with self.assertRaises(ValueError):reconcile(arm,unit*512,seq)
            seq[290]+=1
            with self.assertRaises(ValueError):reconcile(arm,unit,seq)
        original=load(BASE/"checks/historical-units.json")
        self.assertEqual(len(original["records"]),16)
        self.assertEqual(original["source"],digest(BASE.parents[1]/"tools/rf_behavior_receipt.py"))
        for r in original["records"]:
            self.assertEqual(r["clock"],r["per"]*512)
            self.assertEqual(r["rejected"],["short","wrong"])

    @unittest.skipIf(os.name=="nt","symlinks are used on the training host")
    def test_view_preserves_record(self):
        import json
        arm="L_td";wave="c01-"+arm
        seeds=list(range(941001,941009))
        unit=substeps(arm,1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/"run"/wave
            run.mkdir(parents=True)
            (root/"scores").mkdir()
            (root/"records").mkdir()
            save(root/"design.json",dict(waves={wave:dict(arm=arm,seeds=seeds,cohort=0)}))
            save(run/"run.json",dict(seeds=seeds))
            logs={};learners={}
            def lines(path,rows):
                path.write_text("".join(json.dumps(r)+"\n" for r in rows))
            lines(run/"blocks.jsonl",[dict(update=i,physical_steps=i*unit,checkpoint={str(s):str(i) for s in seeds})
                                     for i in range(1,513)])
            for s in map(str,seeds):
                (run/s).mkdir()
                f=run/s/"progress.jsonl"
                lines(f,[dict(update=i,physics_steps=i*unit,optimizer_steps=i*32,policy_decisions=i*16384,
                              checkpoint=dict(sha256=str(i))) for i in range(1,513)])
                logs[s]=digest(f)
                learners[s]=dict(checkpoints={str(i):dict(checkpoint=str(i)) for i in POINTS})
            record=dict(method=arm,seeds=seeds,cohort=0,physics=unit,clock=dict(rc=0),logs=logs,learners=learners,
                        total_decisions=67108864,archive=dict(files=104),run=digest(run/"run.json"),
                        blocks=digest(run/"blocks.jsonl"),design=digest(root/"design.json"),
                        audit=digest(BASE.parents[1]/"tools/rf_behavior_audit.py"))
            path=root/"records"/(wave+".json")
            save(path,record)
            before=digest(path)
            target,converted=view(root,wave,record)
            self.assertEqual(before,digest(path))
            self.assertEqual(converted["physics"],524288000)
            self.assertEqual(converted["conversion"]["original"],before)
            self.assertEqual((target/"run"/wave).resolve(),run)
            self.assertEqual((target/"scores").resolve(),root/"scores")
            self.assertEqual(view(root,wave,record),(target,converted))
            with self.assertRaises(ValueError):view(root,wave,dict(record,physics=unit*512))

    def test_first_predictions(self):
        first=BASE/"early/c01-high/forecast-128.json"
        f=load(first)
        plan=load(BASE/"design.json")
        self.assertEqual(f["at_update"],128)
        self.assertEqual(f["model"],plan["forecast"])
        self.assertEqual(set(f["rows"]),set(map(str,plan["waves"]["c01-high"]["seeds"])))
        for u in (64,128):
            path=BASE/f"checks/c01-high-{u}.json"
            x=load(path);y=load(path.with_suffix(".rechecked.json"))
            self.assertEqual(y["original"],digest(path))
            self.assertEqual(dict(x,source=y["source"],original=digest(path)),y)
            self.assertEqual(y["source"],digest(BASE.parents[1]/"tools/rf_behavior_status.py"))
            self.assertEqual(y["worlds"],4096)
            self.assertEqual(y["adam_each"],32*u)
            self.assertEqual(y["actions"],4096*32*u)
            self.assertEqual(y["physical_steps"],100*y["actions"])
        self.assertEqual(x["forecasts"],{"128":digest(first)})
        self.assertEqual(x["run"],f["run"])
        for s,row in f["rows"].items():
            self.assertEqual(row["checkpoint"],x["learners"][s]["checkpoints"]["128"]["checkpoint"])
            self.assertTrue(all(len(v)==7 and all(0<=t<=1 for t in v) for v in row["estimates"].values()))

    def test_paired(self):
        def side(name,score,pred):
            return dict(cohort=0,wave=name,train_s=100,cost_s=110,
                seeds={"941001":dict(final=[score,.1],forecast={"384":dict(pred={"history":[pred]})})})
        gap=paired(side("method",.72,.76),side("high",.80,.79))["seeds"][0]
        self.assertAlmostEqual(gap["success_loss_pp"],8)
        self.assertAlmostEqual(gap["predicted_loss_pp"]["history"],3)
        self.assertTrue(gap["exceeds_bound"])

    def test_probe_report(self):
        from tools.rf_behavior_probe_report import aggregate
        r=load(BASE/"checks/c01-high-probe128.json")
        meta=load(BASE/"bundles/c01-high-probe128.json")
        self.assertEqual((r["archive"],len(r["seeds"]),r["quota"]),(meta["sha256"],8,[4,16]))
        self.assertEqual(r["source"],digest(BASE.parents[1]/"tools/rf_behavior_probe_report.py"))
        for axis in ("N","L"):
            recomputed=aggregate([row[axis] for row in r["seeds"].values()])
            self.assertEqual(r["results"][axis],recomputed)
            for row in r["seeds"].values():
                v=row[axis]
                self.assertAlmostEqual(v["uniform_expectation"],.75*v["all_low"]+.25*v["all_high"])
                self.assertLessEqual(v["hindsight"],min(v[k] for k in ("td","event","guard","random","outcome")))

    @unittest.skipUnless(importlib.util.find_spec("numpy"),"NumPy required for probe arrays")
    def test_quota_and_oracle(self):
        import numpy as np
        from robofidelity.behavior import RULES
        from tools.rf_behavior_probe_report import costs
        mag=np.zeros((20,16,2,5))
        mag[:,:4,0,:]=1
        mask=np.zeros((20,16),bool)
        mask[:,4:8]=True
        masks={m:mask for m in RULES}
        result=costs(mag.reshape(320,2,5),np.ones(5),masks)
        self.assertEqual(result["hindsight"],0)
        self.assertGreater(result["random"],result["uniform_expectation"])
        mask[3,1]=True
        with self.assertRaises(ValueError):costs(mag.reshape(320,2,5),np.ones(5),masks)


if __name__=="__main__":unittest.main()
