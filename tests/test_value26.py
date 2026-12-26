import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from tools import rf_value26 as study, rf_reconcile26
from robofidelity import value26 as rules

ROOT=Path(__file__).resolve().parents[1]


class ValueStudy(unittest.TestCase):
    def test_calibration_boundary(self):
        def fake(path):
            group=path.stem
            seeds=study.TRAIN if group.startswith("b1") else study.TEST
            return dict(plan=rf_reconcile26.GPU,models={str(s):dict(ck={str(a):"abc" for a in study.AGES}) for s in seeds})
        with patch.object(study,"read",fake),patch.object(study,"sha",return_value="abc"):
            jobs=study.jobs(ROOT)
        self.assertFalse(set(study.TRAIN)&set(study.TEST))
        self.assertEqual(len(jobs),150)
        seen=set()
        for key,j in jobs.items():
            self.assertTrue(set(j["needs"])<=seen)
            self.assertTrue(j["cpu"] and j["python"]=="py40")
            for name in j["needs"]:
                self.assertEqual((j["dt"],j["age"]),(jobs[name]["dt"],jobs[name]["age"]))
            if j["kind"]=="test":
                self.assertEqual(len(j["needs"]),1)
                self.assertIn(j["seed"],study.TEST)
                fit=jobs[j["needs"][0]]
                self.assertEqual([jobs[n]["seed"] for n in fit["needs"]],list(study.TRAIN))
            seen.add(key)

    def test_release_scope(self):
        d=ROOT/"data/review26"
        sources=json.loads((d/"p08.json").read_bytes())["releases"]
        self.assertEqual(sum(x["uploaded"] for x in sources.values()),702)
        self.assertEqual(sum(x["ledger"] for x in sources.values()),691)
        cb=sources["p04-dev-cb4921852235"]
        self.assertEqual(cb["excluded"][0]["state"],"starter")
        self.assertEqual(cb["rows"]["P04-dev-P8-c-942"]["ledger_ids"],[885720185])
        releases=json.loads((d/"releases.json").read_bytes())["releases"]
        self.assertEqual(sum(len(x["assets"]) for x in releases.values()),1510)
        self.assertEqual(sum(x["matches"] for x in releases.values()),1394)
        archived=json.loads((d/"console.json").read_bytes())
        for r in archived["manifest"]:
            proof=archived["verified"]["next22-"+r["name"]+".zst"]
            self.assertTrue(proof["full"])
            self.assertEqual(proof["sha256"],r["packed_sha256"])
            self.assertEqual(proof["bytes"],r["packed_bytes"])

    @unittest.skipUnless(importlib.util.find_spec("torch"),"torch")
    def test_private(self):
        import torch as t
        s=t.zeros(4,512)
        m=rules.select(s)
        self.assertTrue(m[:,:128].all() and not m[:,128:].any())
        s[1:]=t.randn(3,512)
        other=rules.select(s)
        self.assertTrue(t.equal(other[0],m[0]) and (other.sum(1)==128).all())

    @unittest.skipUnless(importlib.util.find_spec("torch"),"torch")
    def test_projection(self):
        import torch as t
        t.manual_seed(51)
        net=SimpleNamespace(actor=t.nn.Linear(3,2),logstd=t.zeros(2))
        a,b=[dict(x=t.randn(32,3),a=t.randn(32,2),adv=t.randn(32)) for _ in range(2)]
        identical,norm=rules.projected(net,a,a)
        self.assertTrue((identical==0).all() and norm==0)
        p,den=rules.projected(net,a,b)
        self.assertTrue(den>0)
        self.assertAlmostEqual(float(p.mean())/den,1,places=5)
        self.assertTrue(t.allclose(rules.projected(net,b,a)[0],p))
