"""Offline invariants for multi-robot acceleration, real raw records and comparison eligibility."""
from pathlib import Path
import hashlib
import json
import sys
import unittest
import xml.etree.ElementTree as ET
from tools import rf_cross_train as train
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/cross22"


def read(key):return json.loads((DATA/key).read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


class Cross(unittest.TestCase):
    def test_primary(self):
        scope=(ROOT/"RESEARCH.md").read_text(encoding="utf8")
        for phrase in ("面向大规模机器人强化学习","Go2","G1","Franka","4.74","3.0861","B0","B1","B2","B3",
                       "T1/T3","Q3/Q1","不能继承","同机复测"):
            self.assertIn(phrase,scope)
        cfg=json.loads((ROOT/"config/acceleration.json").read_bytes())
        self.assertEqual(cfg["current"]["long23_platforms"],["Go2","G1","Franka"])
        self.assertEqual(cfg["current"]["platforms"],["Go2","G1","Franka","LEAP Hand"])
        self.assertEqual(cfg["comparisons"],dict(B0="independent",B1="v3_fixed_batch",
                         B2="fastest_qualified_batched_fixed",B3="full_adaptive_dynamic"))
        self.assertEqual(cfg["required_ratios"],["B1/B0","B3/B0","B3/B1","B3/B2"])
        hist=cfg["v3_history"]
        raw=json.loads((ROOT/hist["path"]).read_bytes())
        self.assertAlmostEqual(raw["long-F"]["steady_rate"]/raw["reference"]["steady_rate"],hist["steady_gain"])
        self.assertFalse(hist["inherited_credit"])
        self.assertIsNone(cfg["current"]["deadline"])

    def test_sources(self):
        spec=read("models/manifest.json")
        self.assertEqual(len(spec["files"]),7)
        for k,r in spec["files"].items():
            p=DATA/"models"/k
            self.assertEqual(sha(p),r["local"])
            if p.suffix==".xml":ET.parse(p)
        for key in ("unitree_g1","franka_emika_panda"):
            self.assertTrue((DATA/"models"/key/"LICENSE").is_file())

    def test_controls(self):
        r=read("baseline.json")
        self.assertEqual(set(r["receipts"]),set(train.specs()))
        self.assertEqual(len(r["receipts"]),32)
        for k,h in r["pins"].items():self.assertEqual(sha(ROOT/k),h,k)
        for row in r["arms"].values():
            self.assertEqual(row["seeds"],list(train.SEEDS))
            self.assertEqual(row["denominator"],192)
            self.assertEqual(sum(row["per_checkpoint"]["128"]),row["final"])
            self.assertEqual(row["zero_trials"],24)
        self.assertEqual(r["arms"]["g1-1"]["final"],0)
        self.assertEqual(r["arms"]["panda-1"]["zero_success"],24)

    def test_contact(self):
        r=read("contact-smoke.json")
        self.assertTrue(r["repeat"] and r["shape_groups_exact"] and r["guard"])
        self.assertFalse(r["timed"])
        self.assertEqual(sha(ROOT/"robofidelity/contact22.cu"),r["cuda"])
        self.assertEqual(sha(ROOT/"tools/rf_cross_cuda.py"),r["source"])
        self.assertEqual({k:q["nv"]for k,q in r["robots"].items()},{"g1":35,"panda":15})
        for v in r["robots"].values():
            self.assertEqual(v["samples"],52)
            self.assertEqual(sum(row[0]!=0 for row in v["rows"]),v["fallback"])
            self.assertLess(max(row[3]for row in v["rows"]),1.01e-7)

    def test_scheduler(self):
        for dev in ("cpu","cuda"):
            base=read(f"replay/{dev}-independent.json")
            proof=read(f"replay/{dev}-audit.json")
            for i,k in enumerate(("independent","fixed","dynamic")):
                path=f"replay/{dev}-{k}.json"
                self.assertEqual(sha(DATA/path),proof["digests"][i])
                r=read(path)
                self.assertEqual(set(r["records"]),set(base["records"]))
                self.assertEqual(len(r["records"]),12)
                self.assertEqual(r["logical_steps"],3584)
                self.assertEqual(r["source"],sha(ROOT/"tools/rf_cross_pool.py"))
                self.assertEqual(sum(q["idle"]for q in r["service"]),proof["results"][k]["idle"])
                for s,z in r["records"].items():
                    self.assertGreaterEqual(z["admission"],z["arrival"])
                    self.assertEqual(base["records"][s]["trace"],z["trace"])
                    self.assertEqual(z["init"],base["records"][s]["init"])
            self.assertLess(proof["results"]["dynamic"]["idle"],proof["results"]["fixed"]["idle"])
