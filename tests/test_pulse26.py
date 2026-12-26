import unittest
from pathlib import Path
import importlib.util
from unittest.mock import patch

from tools import rf_pulse26 as exp,rf_batch26

class Pulses(unittest.TestCase):
    def test_information(self):
        self.assertFalse(set(exp.TRAIN)&set(exp.TEST))
        self.assertFalse(set(exp.TEST)&set(exp.prior.TEST))
        self.assertNotIn(2319021,exp.TEST)
        inputs={str(s):dict(ck={str(u):"a" for u in exp.AGES}) for s in (*exp.TEST,*exp.TRAIN)}
        with patch.object(exp,"read",return_value=dict(plan=exp.GPU,models=inputs)), \
             patch.object(exp,"sha",side_effect=lambda p:exp.DEX if p.name=="plan.json" else "a"):
            tasks=exp.jobs(Path("."))
        self.assertEqual(len(tasks),44)
        for key,j in tasks.items():
            if j["kind"]!="fit":
                self.assertEqual(rf_batch26.task(key,j)["hold"][2],exp.DEX)
            else:
                self.assertEqual(len(j["needs"]),8)
                self.assertEqual({tasks[z]["seed"] for z in j["needs"]},set(exp.TRAIN))

    @unittest.skipUnless(importlib.util.find_spec("torch"),"torch")
    def test_label(self):
        import torch as t
        from types import SimpleNamespace
        model=SimpleNamespace(actor=t.nn.Sequential(t.nn.Linear(3,4),t.nn.ELU(),t.nn.Linear(4,2)),logstd=t.zeros(2))
        row=[t.randn(7,3),t.randn(7,2),t.randn(7),t.randn(7),t.randn(7),t.zeros(7,dtype=t.bool),
             t.zeros(7,dtype=t.bool),t.randn(7),t.randn(7,6),t.ones(7)]
        y,d=exp.rule.labels(model,row,row)
        self.assertTrue((y==0).all() and (d==0).all())
        changed=[x.clone() for x in row]
        changed[4]+=1
        y,d=exp.rule.labels(model,row,changed)
        self.assertTrue(t.allclose(y[:,0],t.ones(7)))
        changed[0]+=1
        with self.assertRaises(ValueError):
            exp.rule.labels(model,row,changed)
