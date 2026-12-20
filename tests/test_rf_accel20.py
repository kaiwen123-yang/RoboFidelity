"""Offline receipts and independent arithmetic, no GPU dependency."""
from pathlib import Path
import hashlib
import json
from statistics import median
import unittest
from tools import rf_accel_time

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/accel20"


def sha(p):
    return hashlib.sha256((ROOT/p).read_bytes()).hexdigest()


def load(key):
    return json.loads((DATA/(key+".json")).read_bytes())


class Acceleration(unittest.TestCase):
    def test_plan_and_trials(self):
        p=load("plan")
        self.assertIsNone(p["deadline"])
        self.assertEqual(len(set(p["order"])),23)
        self.assertEqual(set(p["matrix"]),set(p["order"]))
        self.assertEqual([x[6:] for x in p["order"] if x.startswith("test1-")],
                         [x[6:] for x in reversed(p["order"]) if x.startswith("test2-")])
        for path,value in p["files"].items():
            self.assertEqual(sha(path),value,path)
        for name,value in p["evidence"].items():
            self.assertEqual(sha(DATA/(name+".json")),value)
        a,b,c=map(load,p["smoke"])
        for candidate in (b,c):
            self.assertEqual(candidate["actors"],a["actors"])
            self.assertEqual(candidate["masks"],a["masks"])
            self.assertEqual(candidate["per_learner_steps"],2048000)
            self.assertEqual(candidate["warnings"],a["warnings"])
        self.assertTrue(all(r["exact"] for r in load("smoke-audit").values()))

    def test_layout_receipts(self):
        r=load("layout-audit")
        self.assertEqual(set(r["identities"]),{"shared","fused","move","solo"})
        for k,v in r["identities"].items():
            self.assertTrue(v["exact"] and v["logs"]["weights"])
            self.assertEqual(v["logs"]["updates"],4)
            self.assertEqual(v["logs"]["lanes"],1 if k=="solo" else 8)
            self.assertEqual(len(v["logs"]["log_fields"]),17)
            self.assertEqual(len(v["keys"]),9)
        seconds={k:v["seconds"] for k,v in r["seconds"].items()}
        for key,ref in (("shared","serial"),("fused","shared")):
            self.assertAlmostEqual(r["saving_pct"][key],
                100*(1-seconds["layout-"+key]/seconds["layout-"+ref]))

    def test_time_to_quality(self):
        clock={u:1000-u for u in rf_accel_time.POINTS}
        yes={u:u in (64,128,384,448) for u in clock}
        a=rf_accel_time.summarize(yes,clock)
        self.assertEqual(a,dict(start=64,confirm=128,observed_s=616,first_pair_receipt_s=936))
        self.assertIsNone(rf_accel_time.summarize({u:u in (128,512) for u in clock},clock)["confirm"])
        r=load("observed")
        self.assertEqual(r["source"],sha("tools/rf_accel_time.py"))
        self.assertEqual(rf_accel_time.report(r["waves"])["by_method"],r["by_method"])
        self.assertEqual(sum(t["confirmed"] for t in r["by_method"].values()),42)
        self.assertEqual(sum(t["failed"] for t in r["by_method"].values()),166)

    def test_price_ablation(self):
        d=load("price-ablation")
        self.assertEqual(d["source"],sha("tools/rf_accel_decisions.py"))
        self.assertEqual(d["price"],sha(DATA/"price.json"))
        self.assertEqual(d["model"],sha(DATA/"model.json"))
        for k,v in d["mean"].items():
            self.assertAlmostEqual(v,sum(x[k] if k=="uniform" else x["metrics"][k]["proxy"]
                                         for x in d["rows"].values())/4)
        self.assertLess(d["mean"]["ratio"],d["mean"]["gain"])
        self.assertLess(d["mean"]["reversed_price"],d["mean"]["gain"])

    def test_fusion(self):
        r=load("kernels-4096")
        self.assertEqual(r["variants"],sha("robofidelity/accel_solver.py"))
        self.assertEqual(r["width"],4096)
        for key in ("grad18","jt18"):
            h=r["hooks"][key]["variant"]
            self.assertEqual(h["paired"],h["dispatch"])
            self.assertGreater(h["paired"],0)
            self.assertTrue(r["summary"][key]["admissible"])
            self.assertEqual(r["summary"][key]["exact_decisions"],9)
            self.assertTrue(all(b["fixed"]["final"]==b[key]["final"] for b in r["rates"]))

    def test_subcycling(self):
        for name in ("mixed1","mixed512","mixed4096"):
            r=load(name)
            if name!="mixed1":
                self.assertEqual(r["implementation"],sha("tools/rf_accel_world.py"))
            self.assertEqual(r["source"],sha("tools/rf_accel_probe.py"))
            self.assertTrue(r["admissible"])
            self.assertEqual(len(r["identity"]),6)
            self.assertEqual(len(r["rows"]),r["requested"])
            self.assertTrue(all(not (v["serial"] or v["shared"] or v["invalid"]) and v["contrast"]>0
                                for v in r["identity"]))
            self.assertTrue(all(not b["delta"] for b in r["rows"]))
            for k,d in r["savings"].items():
                rates=[b["ms"]["shared"]/b["ms"][k] for b in r["rows"]]
                self.assertAlmostEqual(100*(1-median(rates)),d["median_saving_pct"])
                self.assertEqual(d["wins"],sum(v<1 for v in rates))

    def test_rejoin(self):
        r=load("slots-1")
        self.assertEqual(r["source"],sha("tools/rf_accel_slots.py"))
        self.assertEqual(r["world"],sha("tools/rf_accel_world.py"))
        ticks={s:0 for s in r["ticks"]}
        for frame in r["frames"]:
            self.assertEqual(frame["roster"],[row["policy"] for row in frame["rows"]])
            for i,row in enumerate(frame["rows"]):
                s=str(row["policy"])
                self.assertEqual((i,ticks[s],[]),(row["slot"],row["action"],row["delta"]))
                self.assertEqual(row["fields"],r["reference"][s+"-"+str(ticks[s])])
                ticks[s]+=1
        self.assertTrue(r["exact"])
        self.assertEqual(ticks,r["ticks"])
        self.assertEqual(sum(ticks.values()),25)

    def test_calibration(self):
        p=load("price")
        r=load("price-raw")
        self.assertEqual(p["raw"],sha(DATA/"price-raw.json"))
        self.assertEqual(r["source"],sha("tools/rf_accel_fit.py"))
        self.assertEqual(len(r["rows"]),12)
        for k in ("fast","slow"):
            self.assertAlmostEqual(p["raw_"+k],median((row[k]-row["low"])/1024 for row in r["rows"]))
        model,held=load("model"),load("held")
        self.assertEqual(held["model"],sha(DATA/"model.json"))
        self.assertFalse(set(model["trained"])&set(held["seeds"]))
        self.assertEqual(len(model["models"]),3)
        self.assertEqual(held["n"],7680)
        self.assertLess(held["best_after"],held["predicted"])
        self.assertGreater(held["probability_only"],held["uniform"])
