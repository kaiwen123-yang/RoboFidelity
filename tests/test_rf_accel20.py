"""Offline receipts and independent arithmetic, no GPU dependency."""
from pathlib import Path
import hashlib
import json
from statistics import median
import unittest

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/accel20"


def sha(p):
    return hashlib.sha256((ROOT/p).read_bytes()).hexdigest()


def load(key):
    return json.loads((DATA/(key+".json")).read_bytes())


class Acceleration(unittest.TestCase):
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
