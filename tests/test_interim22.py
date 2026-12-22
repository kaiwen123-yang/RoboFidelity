"""The interim snapshot cannot be used as a five-age gate."""
import json
import unittest
from pathlib import Path
import hashlib

HERE=Path(__file__).resolve().parents[1]/"data/next22"


class Interim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc=json.loads((HERE/"interim-512.json").read_bytes())

    def test_scope(self):
        data=self.doc["r2"]
        self.assertEqual(len(data["inputs"]),24)
        self.assertEqual(set(data["early8"]["seeds"]),set(data["late8"]["seeds"]))
        self.assertEqual(data["late16"]["cases"],96)
        self.assertEqual(len(data["late16"]["methods"]),17)
        self.assertNotIn("frozen",self.doc)
        self.assertNotIn("complete",self.doc)
        self.assertEqual(self.doc["plan"],json.loads((HERE/"registration.json").read_bytes())["evidence"]["cpu.json"])

    def test_stress(self):
        data=self.doc["r3"]
        raw=(HERE/"r3.json").read_bytes()
        self.assertEqual(data["gate"],hashlib.sha256(raw).hexdigest())
        proof=json.loads(raw)
        for k,status in data["total"].items():
            choices=[v[k] for v in data["rows"].values()]
            for m in ("success","falls","gained","lost"):
                self.assertEqual(status[m],sum(v[m] for v in choices))
            self.assertEqual(status["success"]-data["total"]["e02"]["success"],status["gained"]-status["lost"])
            for cond,results in data["rows"].items():
                a=results[k]
                self.assertEqual(len(a["by_seed"]),16)
                self.assertEqual(sum(a["by_seed"]),a["gained"]-a["lost"])
                if k!="e02":
                    z=proof["rows"][cond+"-"+k]
                    self.assertEqual((z["success"],z["differ"],z["falls"]),(a["success"],a["lost"]+a["gained"],a["falls"]))

    def test_probe_inputs(self):
        snapshots=self.doc["pilot_only"]
        for k,v in snapshots["state02"].items():
            self.assertEqual(v["initial"],snapshots["state10"][k]["initial"])
        for file in ("paired40","paired42"):
            cp=json.loads((HERE/(file+".json")).read_bytes())
            self.assertEqual(cp["updates"],2)
            self.assertEqual(len(cp["learners"]),8)
