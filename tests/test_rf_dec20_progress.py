"""Offline cross-checks of D54's first two short blocks and the shared 320-update prefix."""
import json
from pathlib import Path
import unittest

from tools import rf_dec20_progress as audit, rf_prefix_view as view

ROOT=Path(__file__).resolve().parents[1]


class Progress(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=json.loads(view.DATA.read_bytes())

    def test_sources(self):
        self.assertEqual(self.d["layout_sha"],audit.sha(ROOT/"data/accel20/layout-audit.json"))
        for name,value in self.d["plans"].items():
            self.assertEqual(value,audit.sha(ROOT/"data"/name/"plan.json"))
        self.assertEqual(len(self.d["short"]),18)
        self.assertEqual(len(self.d["rechecked"]),12)
        self.assertTrue(all(self.d["rechecked"].values()))

    def test_paired_clocks(self):
        for label,result in self.d["comparisons"].items():
            method,ref=label.split("-vs-")
            self.assertEqual(result,audit.pair(self.d["short"],method,ref))
        for b in ("p1-","p2-"):
            row=self.d["short"]
            for a,c in [("joint","gray"),("tail","protected"),("gray","groups")]:
                self.assertEqual(row[b+a]["substeps"],row[b+c]["substeps"])
        self.assertNotIn("f1-gray",self.d["completed"])

    def test_replay(self):
        for name,p in self.d["prefixes"].items():
            self.assertEqual([d["end"] for d in p["blocks"]],list(audit.POINTS[:5]))
            self.assertEqual(len(p["seeds"]),8)
            self.assertEqual(sum(p["falls_by_seed"].values()),sum(d["falls"] for d in p["blocks"]))
            for d in p["blocks"]:
                h=d["high_lanes_histogram"]
                self.assertEqual(sum(h),2048)
                self.assertEqual(sum(h[1:8]),d["mixed"])
                self.assertEqual(sum(i*c for i,c in enumerate(h)),d["high"])
                self.assertEqual((d["high"]+64*32*8)*25600,d["substeps"])
        for name,r in self.d["completed"].items():
            self.assertEqual(len(r["by_point"]),8)
            self.assertAlmostEqual(r["accounted"],r["train"]+r["external_s"])
            hits={int(u):list(map(str,d["hits"])) for u,d in r["by_point"].items()}
            self.assertEqual(len(r["final"]),8)
            for seed,v in r["final"].items():
                ok=(v["passed"]>=816 and min(v["straight"],v["now"],v["lag30"])>=256 and
                    v["fall"]<=11 and not (v["nonfinite"] or v["joint_limit"]))
                self.assertEqual(seed in hits[512],ok)
                first=next((u for u in audit.POINTS[1:] if seed in hits[u-64] and seed in hits[u]),None)
                self.assertEqual(first,(r["first_pair"][seed] or {}).get("confirm"))

    def test_render(self):
        self.assertEqual(view.OUT.read_text(encoding="utf8"),view.build(self.d))
