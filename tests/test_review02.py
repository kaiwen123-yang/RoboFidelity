import json
from pathlib import Path
import unittest

from tools import rf_review02 as review, rf_restore27 as recovery

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/review02"


def read(p):
    return json.loads(p.read_bytes())


class Review02(unittest.TestCase):
    def test_matched_evidence(self):
        x = read(DATA / "paired.json")
        src = read(DATA / "observed.json")
        self.assertEqual(x, review.summarize(src, x["evidence"]))
        self.assertIsNone(x["formal_speedup"])
        self.assertEqual(x["evidence"]["distinct_groups"], 38)
        self.assertEqual(len({r["trajectory"] for r in x["evidence"]["runs"].values()}), 38)
        self.assertEqual(x["evidence"]["panel_rows"], 40*8*72)
        self.assertEqual(x["effects"]["early"]["leave_one_out"][0], [-212,653])
        z = x["effects"]["interaction_among_early"]
        self.assertEqual(z["sum"], [-519,9,0,0])
        self.assertEqual(z["n"], 15)
        self.assertEqual(z["leave_one_out"][0], [-743,-170])
        src["by_seed"]["2319043"]["actual"][0] += 1
        with self.assertRaises(ValueError):
            review.effects(src)

    def test_sites(self):
        x = read(DATA/"site.json")
        self.assertEqual(len(x["development"]), 75)
        self.assertEqual(sum(v["tasks"] for v in x["D57"].values()), 702)
        self.assertEqual(sum(v["assets"] for v in x["releases"].values()), 1607)
        for batch,v in x["development"].items():
            reg = read(ROOT/f"data/review{batch[-2:]}/{batch}.json")
            self.assertEqual(v["plan"], reg["plan"])
            self.assertEqual(v["ledger"]["plan"], reg["plan"])
            self.assertEqual(sum(v["terminal"].values()), reg["task_count"])

    def test_pilot_recovery(self):
        m = read(DATA / "pilots-clean.json")
        self.assertEqual(m["count"],len(m["files"]))
        self.assertEqual(m["bytes"],sum(v[1] for v in m["files"].values()))
        for key,(keep,n,h) in m["files"].items():
            self.assertNotIn(keep,m["files"])
            self.assertEqual(key.split("/")[-2:],keep.split("/")[-2:])
            self.assertEqual(key.split("/")[0],keep.split("/")[0])
            self.assertTrue(key.endswith("/update-000012.pt"))
            self.assertEqual(len(h),64)
        for batch in m["proof"]:
            key=next(k for k in m["files"] if k.startswith(batch+"/"))
            r=recovery.resolve(key)
            self.assertEqual([r["retained"],r["size"],r["sha256"]],m["files"][key])
            self.assertEqual(r["archive_sha256"],m["proof"][batch]["sha256"])
