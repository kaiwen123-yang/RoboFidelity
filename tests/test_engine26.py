import importlib.util
import collections
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as NS

from tools import rf_engine26 as design, rf_hybrid26, rf_graph26


class Engine(unittest.TestCase):
    def test_inputs_and_block_balance(self):
        with patch.object(design,"sha",side_effect=[design.STATE,design.MASK]):
            tasks=design.jobs(Path("."))
        self.assertEqual(collections.Counter(j["kind"] for j in tasks.values()),
            dict(build=1,adjoint=8,hybrid=36,training=16,compare=8,migration=8))
        ready=set()
        for k,j in tasks.items():
            self.assertTrue(set(j.get("needs",()))<=ready)
            ready.add(k)
        for stage in ("adjoint","hybrid","training","migration"):
            arms=[[tuple(j.get(k) for k in ("dt","worlds","high","low","method"))
                   for j in tasks.values() if j["kind"]==stage and j["block"]==b] for b in (1,2)]
            self.assertEqual(arms[1],arms[0][::-1])

    def test_compilation_source(self):
        code=rf_hybrid26.translation()
        self.assertEqual(code.count('#include "go2_fast.cu"'),1)
        self.assertIn("id=order[blockIdx.x]",code)
        self.assertEqual(code.count("cooperative::mapped26<<<"),1)
        self.assertIn("n%1024",code)
        for n in design.WIDTHS:
            self.assertEqual(3*n//1024*256+n//4,n)

    def test_moved_identity(self):
        reference=[dict(identities={"2":dict(adam="p"),"6":dict(adam="q")})]
        moved=[dict(identities={"6":dict(adam="q"),"2":dict(adam="p")})]
        self.assertIsNone(rf_graph26.mismatch(reference,moved)["first"])
        moved[0]["identities"]["6"]["adam"]="z"
        self.assertEqual(rf_graph26.mismatch(reference,moved)["first"],[1,6,"adam","q","z"])
        with self.assertRaises(ValueError):
            rf_graph26.mismatch(reference,[])

    @unittest.skipUnless(importlib.util.find_spec("torch"),"needs torch")
    def test_prepared_steps(self):
        import torch as t
        from tools import rf_wide as wide,rf_worker23
        from robofidelity import graph26
        t.set_num_threads(1)
        dev=t.device("cpu")
        def make():
            bank=wide.Bank(24,dev)
            gen=[bank.assign(i,100+i)[0]for i in range(24)]
            return NS(bank=bank,s=24,w=16,sim=NS(scale=t.tensor([.18,.32,.4]*4)),gen=gen,device=dev,a=NS())
        p,q=make(),make()
        rf_worker23.install(p)
        graph26.install(q,use_graph=False)
        for _ in range(2):
            rand=lambda *shape:t.randn(24,32,16,*shape)
            x=[rand(45),rand(12),rand(),rand(),rand(),rand()>2,rand()>1,rand(),rand(6),rand(),rand()]
            x[2].zero_()
            u=p.learn(x)
            v=q.learn(x)
            for h,l in zip(u,v,strict=True):
                self.assertTrue(t.equal(h,l))
            for k in ("p","m","v"):
                for a,b in zip(getattr(p.bank,k),getattr(q.bank,k),strict=True):
                    self.assertTrue(t.equal(a,b))
            self.assertTrue(t.equal(p.bank.step,q.bank.step))
            self.assertTrue(all(t.equal(a.get_state(),b.get_state()) for a,b in zip(p.gen,q.gen,strict=True)))
