"""Regenerate the offline page and reconcile the terminal result table to the signed job set."""
from pathlib import Path
from hashlib import sha256
import json
import unittest
from tools import rf_view27 as view
from tools.rf_jointaudit27 import FIELDS
from tools.rf_relay26 import METHODS,REPEAT


def load(name):
    return json.loads((view.BASE/(name+".json")).read_bytes())


class Results(unittest.TestCase):
    def test_append_only_result_links(self):
        reports=load("outcome27")
        seen=set()
        for f in sorted(view.BASE.glob("*-results.json")):
            d=json.loads(f.read_bytes())
            a=d["_evidence"]
            key=a["report_job"]
            self.assertNotIn(key,seen)
            seen.add(key)
            self.assertEqual(f.stem,key+"-results")
            self.assertEqual(a["report_plan"],reports["plan"])
            self.assertEqual(reports["jobs"][key]["source"],a["source"])
            z=a["verified_ledger"]
            self.assertEqual(z["plan"],load(a["source"])["plan"])
            self.assertEqual(z["name"],a["source"]+"-"+z["plan"][:12]+".zip")
            self.assertTrue(z["id"]>0 and z["bytes"]>0 and a["terminal_publication"])
            self.assertEqual(z["tag"],"rf-dev27-20261227")
            for k in (z["sha256"],z["members"],a["report_receipt_sha256"]):
                self.assertRegex(k,"^[0-9a-f]{64}$")
            self.assertEqual(a["matched_on_windows"],a["tiny_interval_differences"]==0)
        self.assertIn("joint64",seen)

    def test_repair(self):
        r=load("joint64-results")
        self.assertEqual(set(r["arms"]),set(METHODS))
        self.assertEqual(set(r["repeats"]),set(REPEAT))
        self.assertEqual(len(r["rechecks"]),6)
        for k in ("repeats","rechecks"):
            self.assertTrue(all(w["eligible"] and w["first"] is None for w in r[k].values()))
        self.assertEqual([z["states"] for z in r["inputs"]],[dict(failed=6,blocked=29,done=39),dict(done=40)])
        z=r["layout"]
        self.assertTrue(z["exact"] and not z["changed"] and z["first"] is None)
        x,y=z["dynamic"],z["waves"]
        self.assertAlmostEqual(z["training_saving"],1-sum(x["times"])/sum(y["times"]))
        self.assertAlmostEqual(z["with_one_exam_saving"],1-x["elapsed_with_exam"]/y["elapsed_with_exam"])
        for arm,v in r["arms"].items():
            self.assertEqual(v["strict"],sum(q[0] for q in v["by_id"].values()),arm)
            self.assertEqual(v["fall"],sum(q[1] for q in v["by_id"].values()),arm)
            self.assertEqual(set(v["both"]),set(v["anchor"])&set(v["accepted"]),arm)
            self.assertEqual(len(v["by_id"]),24)
        self.assertLess(r["contrasts"]["exchange-periodic"]["strict_pp"]["estimate"],-2)
        self.assertGreater(sum(r["arms"]["exchange"]["order_s"]),sum(r["arms"]["noA"]["order_s"]))

    def test_numerical_route_and_fixed_wave(self):
        x=load("requests")
        self.assertEqual(x["source_sha256"],sha256((view.BASE/"joint64-results.json").read_bytes()).hexdigest())
        for d in x["orders"].values():
            self.assertEqual(set(d["vs_fixed"]),set(FIELDS))
            self.assertTrue(all(v["matching_updates"]==1536 and v["first_different"] is None for v in d["vs_fixed"].values()))
            self.assertEqual(d["vs_general"]["request"]["exact_by_iteration"],[24]+[0]*63)
            self.assertEqual(d["vs_general"]["rng"]["matching_updates"],1536)
            self.assertEqual(d["vs_general"]["physics"]["matching_updates"],0)
            for k,q in d["counts"].items():
                self.assertLessEqual(q["requested"],q["launched_slots"])
                self.assertEqual(q["filled_work_fraction"],q["requested_steps"]/q["padded_steps"])
                if k!="noA":
                    self.assertEqual(q["requested"],529988)
                    self.assertEqual(q["requested_steps"],20184080)

    def test_hand_confirmations_and_spend(self):
        study=load("hand-results")
        snapshots=load("hand-cases")["times"]
        self.assertTrue(study["complete"])
        self.assertEqual(study["inputs"][0]["states"],{"done":59})
        self.assertEqual(len(study["tests"]),18)
        self.assertTrue(all(not one["differences"] for key,pair in study["tests"].items() for one in pair))
        for block,target in ((1,1),(2,4)):
            ids=[]
            for method in ("independent","shared","dynamic","capped"):
                arm=study["arms"][f"train-{block}-{method}"]
                times=sorted(t for t in arm["confirmations"].values() if t is not None)
                self.assertEqual(len(times),target)
                self.assertEqual(arm["t4"],None if target<4 else times[3])
                ids.append({s for s,v in arm["confirmations"].items() if v is not None})
            self.assertTrue(all(z==ids[0] for z in ids))
            for k in ("capped-dynamic","independent-shared","independent-dynamic","shared-dynamic"):
                z=study["arms"][f"compare-{block}-{k}"]
                self.assertTrue(z["eligible"] and not z["evaluation_changes"] and z["training"]["first"] is None)
                self.assertEqual(z["ratio"],None if target<4 else z["t4"][0]/z["t4"][1])
        self.assertEqual(snapshots["512"]["totals"],[478,110,112,68])
        for u,d in snapshots.items():
            self.assertEqual(sum(d["totals"]),768)
            self.assertEqual(sum(map(sum,d["matrix"])),768)
            self.assertEqual(list(map(sum,zip(*d["transitions"].values()))),d["totals"])
            self.assertEqual(sum(d["matrix"][-1][:-1]),d["totals"][1])
            self.assertEqual(sum(z[-1] for z in d["matrix"][:-1]),d["totals"][2])
            for seed,(old,new) in d["pairs"].items():
                near,lost,gained,neither=d["transitions"][seed]
                self.assertEqual((old[0],new[0]),(near+lost,near+gained))
                self.assertEqual(near+lost+gained+neither,64)
        self.assertEqual(set(snapshots["512"]["examples"]),{"2693225","2693205","2693222"})

    def test_offline(self):
        data=view.payload()
        for name in data["sources"]:
            raw=(view.BASE/(name+".json")).read_bytes()
            self.assertNotIn(b"\r",raw,name)
            self.assertTrue(raw.endswith(b"\n"),name)
        self.assertEqual(view.render(),view.OUTPUT.read_bytes())
        self.assertEqual(len(data["actors"]),48)
        self.assertEqual(len(data["ages"]),8)
        self.assertEqual(len(data["arms"]),16)
        self.assertEqual(len(data["forecast"]),18)
        self.assertEqual(len(data["margins"]),3)
        self.assertEqual(len(data["margins"]["256"]["windows"]),12)
        self.assertLess(data["margins"]["256"]["observed"][1],.30)
        self.assertGreater(data["margins"]["256"]["methods"]["original"]["predicted"][1],.49)
        self.assertEqual(set(data["platform"]),{"g1","panda"})
        self.assertEqual(len(data["context"]["panda"]),96)
        self.assertEqual(data["cross"]["g1"]["scores"]["additional"]["exchange"]["success"],706)
        self.assertEqual(data["cross"]["panda"]["scores"]["additional"]["random"]["success"],744)
        self.assertEqual(len(data["cross"]["panda"]["subset"]),3)
        self.assertEqual(data["screen"]["energy"]["strict"],2097)
        self.assertEqual(data["devices"]["seven-small"]["launches"],504)
        self.assertEqual(set(data["clock"]),{"1","2"})
        self.assertNotIn(b"<script src",view.render())
        self.assertNotIn(b"fetch(",view.render())
        self.assertIsNone(data["hands"]["5"]["train-2-independent"]["t4"])
