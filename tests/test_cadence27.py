"""Causal assignment, sample accounting, paired contrasts and release guards."""
from collections import Counter
import importlib.util
import unittest

from robofidelity import cadence27 as policy
from tools import rf_cadence27 as study, rf_batch26 as batch


class Schedule(unittest.TestCase):
    def test_coverage_and_guards(self):
        parents = {str(s):str(s) for s in study.old.TEST}
        jobs = study.design(dict(parents=parents, model="fit", manifest="published"))
        self.assertEqual(Counter(j["kind"] for j in jobs.values()),
                         dict(source=1,release=1,guard=1,train=288,panel=288,pair=48,report=1))
        self.assertEqual(jobs["report"]["after"], list(jobs)[:-1])
        self.assertEqual(jobs["release"]["hold"],["../grip27/lanes-complete.json#plan","==",study.GRIP])
        for name, digest in (("grip27",study.GRIP),("history27",study.HISTORY)):
            self.assertEqual(digest,batch.read(batch.REPO/f"data/review27/{name}.json")["plan"])
        seen = set()
        for k, j in jobs.items():
            self.assertTrue(j["cpu"] and j["python"] == "py40")
            self.assertTrue(set(j.get("needs",[])+j.get("after",[])) <= seen)
            seen.add(k)
            if j["kind"] == "train":
                self.assertEqual(j["needs"], ["guard"])
                self.assertEqual(j["parent"], str(j["seed"]))
                self.assertEqual((j["age"], j["updates"]), (448,20))
                self.assertFalse(j["arm"] in study.REFERENCE)
            if j["kind"] == "pair":
                self.assertEqual(len(j["needs"]), len(policy.ARMS))
                for key in j["needs"]:
                    self.assertEqual((jobs[key]["seed"],jobs[key]["order"]),(j["seed"],j["order"]))


@unittest.skipUnless(importlib.util.find_spec("numpy"), "numerical mask checks")
class Quotas(unittest.TestCase):
    def build(self,arm):
        import numpy as np
        used = np.zeros(512,dtype=bool)
        uniform = np.random.default_rng(1).random(512)
        scores = np.random.default_rng(2).normal(size=(4,512))
        pieces = []
        for i in range(4):
            z = policy.select(arm,8*i,2319025,0,used,uniform,scores[i])
            pieces.append(z)
            used |= z[0]
        return np.concatenate(pieces)

    def test_pairing_support_and_first_block(self):
        import numpy as np
        masks = {arm:self.build(arm) for arm in policy.ARMS}
        self.assertTrue(np.array_equal(masks["priority"][:8], masks["free"][:8]))
        self.assertTrue(np.array_equal(masks["rotate"][:8], masks["coins"][:8]))
        self.assertFalse((masks["priority"][0] & masks["reverse"][0]).any())
        for arm,m in masks.items():
            proof = policy.inspect(m,arm)
            self.assertEqual(int(m.sum()),4096)
            self.assertTrue((m.sum(1) == 128).all())
            self.assertEqual(proof,policy.unpack(np.packbits(m,bitorder="little").tobytes(),arm,1)[0])
            if arm in ("coins","free"):
                self.assertGreater(proof["exposure"][0],0)
            else:
                self.assertEqual(proof["exposure"], [0,512,0,0,0])
                self.assertEqual(proof["changed"],7936 if arm=="phase" else 768)

    def test_compensating_errors(self):
        import numpy as np
        m = self.build("priority")
        m[8:16] = m[:8]
        self.assertEqual(m.sum(),4096)
        with self.assertRaisesRegex(ValueError, "per-world"):
            policy.inspect(m,"priority")
        m = self.build("phase")
        m[[0,1]] = m[[1,0]]
        with self.assertRaisesRegex(ValueError, "staggered"):
            policy.inspect(m,"phase")
        with self.assertRaises(ValueError):
            policy.select("free",0,1,0,np.zeros(512,bool),np.ones(512),np.full(512,np.nan))
        with self.assertRaises(ValueError):
            policy.unpack(b"x", "phase",1)

    def test_tie_and_current_scores_only(self):
        import numpy as np
        used = np.zeros(512,dtype=bool)
        for i in range(4):
            m = policy.select("priority",8*i,2319034,19,used,np.zeros(512),np.ones(512))
            self.assertTrue(np.array_equal(np.flatnonzero(m[0]),np.arange(128*i,128*i+128)))
            used |= m[0]

    def test_paired_cases(self):
        import numpy as np
        records = {}
        for seed in study.old.TEST:
            for order in study.old.ORDERS:
                rows = {}
                for arm in study.ALL:
                    keep = np.zeros(64,dtype=bool)
                    keep[:10+order+int(arm=="priority")] = True
                    rows[arm] = dict(strict=int(keep.sum()), falls=2, limits=0, selected_s=.1,rollout_s=2.,
                                     passes=np.packbits(keep).tobytes().hex(), exposure=[0,10240,0,0,0], changes=0)
                records[seed,order] = rows
        summary = study.summarize(records)
        test = summary["contrasts"]["priority-vs-rotate"]
        self.assertEqual((test["gained"],test["lost"]),(48,0))
        self.assertEqual(test["strict"]["by_order"], [264,288])
        self.assertAlmostEqual(test["strict"]["versus_reference_pp"]["estimate"],100/60)
        self.assertEqual(test["strict"]["versus_reference_pp"]["identities"],24)
        del records[study.old.TEST[0],0]
        with self.assertRaises(ValueError):
            study.summarize(records)
