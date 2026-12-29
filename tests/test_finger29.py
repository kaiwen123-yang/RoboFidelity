import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from tools import rf_finger29 as hand
try:
    import numpy as np
except ImportError:
    np=None


class Hand(unittest.TestCase):
    def test_schedule(self):
        plan=hand.design()
        self.assertEqual(len(plan),364)
        self.assertEqual(sum(j["kind"]=="branch" for j in plan.values()),288)
        self.assertEqual(plan["source"]["hold"][2],hand.PRIOR)
        for j in plan.values():
            self.assertTrue(j["cpu"])
            if j["kind"]=="pair":
                self.assertEqual({plan[k]["arm"] for k in j["needs"]},set(hand.ARMS))

    @unittest.skipUnless(np is not None,"NumPy")
    def test_selection(self):
        z=np.zeros((1024,3))
        z[:,0]=1
        z[:,1]=np.arange(1024)/100.
        masks={a:hand.request(z,a,100) for a in hand.ARMS}
        for key,m in masks.items():
            hand.rule.validate(m,1024)
            self.assertTrue((m[0]==m).all())
            if key.endswith('16'):
                self.assertTrue(((masks['random']!=m).sum(1)==32).all())
        self.assertTrue(masks['slow'][0,:128].all())
        self.assertTrue(masks['fast'][0,-128:].all())
        class View:
            def __init__(self,x):self.x=x
            def numpy(self):return self.x
            def __getitem__(self,index):return View(self.x[index])
        p=SimpleNamespace(q=View(np.tile([0]*19+[0,1,0,0],(1024,1))),
                          v=View(np.tile([0]*21+[1],(1024,1))),support=View(np.ones(1024,dtype=bool)))
        state=SimpleNamespace(env=SimpleNamespace(p=p,age=View(np.full(1024,22))),hand=SimpleNamespace(SETTLE=6))
        self.assertTrue((hand.signal(state,dict(event=np.zeros(1024)))[:,1]==-1).all())

    @unittest.skipUnless(np is not None,"NumPy")
    def test_report(self):
        p=hand.design()
        def get(root,k):
            return dict(job=p[k],results={a:{u:[18+(a=="slow16"),2,0,2] for u in ("16","32")}for a in hand.ARMS})
        with patch.object(hand.study,"receipt",get),patch.object(hand,"read",return_value=dict(state="done")),patch.object(hand.review,"DRAWS",12):
            r=hand.aggregate(Path("."),p["turn-384"])
            self.assertTrue(r["eligible"])
            self.assertAlmostEqual(r["outcomes"]["slow16"]["32"]["success"]["estimate"],100/64)

    def test_signed_handoff(self):
        root=Path(__file__).resolve().parents[1]
        sig=hand.read(root/"data/review29/finger29.json")
        old=hand.read(root/"data/review28/seatleap28.json")
        self.assertEqual(old["plan"],hand.PRIOR)
        self.assertEqual(sig["cpu_capacity"],old["cpu_capacity"])
        self.assertEqual(sig["order"],list(hand.design()))
        for k,j in hand.design().items():
            task=dict(sig["jobs"][k])
            if j["kind"]=="state":
                for name in ("actor","parent","prior"):
                    self.assertEqual(len(task.pop(name)),64)
                self.assertIn(j["seed"],hand.sim.grip.BLOCKS[task.pop("group")])
            self.assertEqual(j,task)
