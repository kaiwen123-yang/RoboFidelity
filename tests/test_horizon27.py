"""No post-selected continuation can enter the legal ranking controls."""
from unittest import TestCase,skipUnless
import importlib.util
import json

from tools import rf_horizon27 as w


class Horizon(TestCase):
    def test_public_order(self):
        bindings={}
        for age in w.history.AGES:
            bindings[f"fit-{age}"]=str(age)
            for seed in w.history.VALID:
                bindings[f"hold-{age}-{seed}"]=str(seed)
        jobs=w.design(bindings)
        self.assertEqual(len(jobs),27)
        self.assertEqual(list(jobs)[:-1],jobs["report"]["after"])
        self.assertEqual(jobs["release"]["hold"],["../transfer27/lanes-complete.json#plan","==",w.TRANSFER])
        self.assertTrue(all(q["cpu"] and q["python"]=="py40" for q in jobs.values()))
        self.assertFalse(set(w.CONTROLS)&{"early","cross","post"})
        ids=set()
        for row in jobs.values():
            if row["kind"]!="probe":
                continue
            self.assertIn(row["seed"],w.history.VALID)
            self.assertEqual(row["needs"],["release"])
            for u in row["windows"]:
                for i in range(row["reps"]):
                    k=w.key(row["seed"],row["age"],u,i)
                    for j in range(w.ORDERS+1):
                        self.assertNotIn(k+j,ids)
                        ids.add(k+j)
        self.assertEqual(len(ids),24*3*8*3)
        self.assertFalse(w.aggregate({})["eligible"])

    def test_withheld_row(self):
        obs=[3.,5.,7.,9.]
        a=w.held_rank(obs,1)
        obs[1]=1.e30
        self.assertEqual(a,w.held_rank(obs,1))
        self.assertAlmostEqual(a,19/3)
        with self.assertRaises(ValueError):
            w.held_rank([1.],0)

    @skipUnless(importlib.util.find_spec("torch"),"D54 CPU preflight")
    def test_advantage_recomputed_and_cross_agrees(self):
        import torch as t
        import numpy as np
        t.set_num_threads(1)
        lo={k:t.arange(16384,dtype=t.float32) for k in (*w.lane.NAMES,"value","adv")}
        hi={k:v.clone() for k,v in lo.items()}
        hi["value"]+=2
        mask=t.arange(512)<128
        b=w.splice(t,hi,lo,mask)
        self.assertLess(abs(float(b["adv"].mean())),1.e-6)
        self.assertTrue(t.equal(b["value"]-b["old"],mask.repeat(32).float()*2))
        self.assertFalse(t.equal(b["adv"],hi["adv"]))
        with self.assertRaises(ValueError):
            w.splice(t,hi,lo,~mask)
        scores={k:t.arange(512) for k in w.CONTROLS}
        result=w.summary(np.random.default_rng(66).random((8,5,512)),scores)
        self.assertAlmostEqual(result[32]["full_other"],result[32]["same_horizon"]["cross"][-1])
        json.dumps(result,allow_nan=False)
