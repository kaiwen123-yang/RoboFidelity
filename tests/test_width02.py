from types import SimpleNamespace
import ctypes as ct
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch

from robofidelity import width02,roll02,budget27,credit02,residual26
from tools import rf_width02 as device,rf_trade02 as audit
from tools.rf_pool import read

try:
    import numpy as np
except ImportError:
    np=None


class PrecisionDose(unittest.TestCase):
    def test_same_device_code(self):
        old=residual26.generate()
        new=width02.source()
        for k,v in old.items():
            self.assertTrue(new[k].startswith(v))
            if k!="guard26.cu":
                self.assertEqual(new[k],v)
        extra=new["guard26.cu"][len(old["guard26.cu"]):]
        self.assertIn("const int first=(n/512)*k;",extra)
        self.assertIn("order+first,rest",extra)
        self.assertIn("<<<first,32",extra)
        self.assertNotIn("rf26::guard",extra)
        self.assertEqual(extra.count("rf26::scalar"),1)
        self.assertEqual(extra.count("rf26::warp"),1)

    def test_decline_or_accept_on_same_work(self):
        self.assertEqual(device.route(False,[10.,12.],[6.,6.]),"fixed")
        self.assertEqual(device.route(True,[10.,12.],[6.,12.]),"fixed")
        self.assertEqual(device.route(True,[10.,12.],[9.,11.]),"aligned")
        self.assertEqual(device.route(False,[10.,12.],[]),"fixed")

    def test_complete_evidence(self):
        p=device.design("v","prior","raw")
        self.assertEqual(len(p),21)
        for k in width02.QUOTAS:
            for i in (1,2):
                self.assertIn("probe-"+str(k),p[f"p{i}-aligned{k}"]["needs"])
                self.assertNotIn("probe-"+str(k),p[f"p{i}-fixed{k}"]["needs"])
        for k in (192,256):
            plan=device.dose_design(k,"v","prior")
            self.assertEqual(len(plan),55)
            for arm in device.METHODS:
                self.assertEqual(plan[arm]["fixed_quota"],k)
                self.assertEqual(plan[arm]["updates"],512)
                self.assertEqual(len(plan[arm+"-report"]["needs"]),9)
            seen=set()
            for name,j in plan.items():
                self.assertTrue(set(j.get("after",[])+j.get("needs",[]))<=seen)
                seen.add(name)
        self.assertEqual(len(audit.comparisons()),21)
        self.assertEqual(len(set(audit.comparisons())),21)
        r=audit.combine({})
        self.assertIsNone(r["formal_speedup"])
        self.assertFalse(r["complete_all_doses"] or r["tradeoff"]["complete_baselines"])

    @unittest.skipIf(np is None,"NumPy")
    def test_earlier_requests_and_exact_new_quotas(self):
        for k in width02.QUOTAS:
            for mode in device.METHODS:
                ids=[71,72]
                book=roll02.Book(ids,mode,32,k)
                trace={str(s):[] for s in ids}
                rng=np.random.default_rng(99)
                for u in range(6):
                    signals=rng.standard_normal((2,512)).astype("f4")
                    moments=rng.standard_normal((2,1,512,12))
                    decisions=[]
                    for i,s in enumerate(ids):
                        action=book.action(s,u,0,signals[i])
                        self.assertEqual(int(action.mask.sum()),k)
                        if u==0 and k==128:
                            ref=credit02.Credit(512,128,12).decide(signals[i],credit02.key("gpu",s,u,0),mode)
                            self.assertTrue(np.array_equal(action.mask,ref.mask))
                        req=np.tile(np.where(action.mask,10,2).astype("<i4"),(32,1))
                        trace[str(s)].append(dict(request=roll02.fingerprint(req)))
                        decisions.append(action)
                    book.update([(s,u) for s in ids],[signals],[decisions],moments)
                with tempfile.TemporaryDirectory() as path:
                    record=book.export(Path(path)/"alloc.npz",trace)
                    self.assertEqual(record["decisions"],12)
        with self.assertRaises(ValueError):
            roll02.Book([17],"signed",32,168)

    @unittest.skipUnless(importlib.util.find_spec("torch"),"Torch CPU exercise on D54")
    def test_abi_and_same_order_at_128(self):
        import torch as t
        for q in width02.QUOTAS:
            p=(t.arange(512)*79%512<q).repeat(3)
            sub=t.where(p,10,2).int()
            order=width02.ordered(sub,q)
            self.assertTrue(t.equal(order.sort().values,t.arange(1536,dtype=t.int32)))
            self.assertTrue((sub[order[:q*3]]==10).all())
            self.assertTrue((sub[order[q*3:]]==2).all())
            if q==128:
                self.assertTrue(t.equal(order,budget27.private_order(sub)))
            old=Mock(return_value=0)
            new=Mock(return_value=0)
            solver=SimpleNamespace(setting="seven",private_order=budget27.private_order,
                                   lib=SimpleNamespace(rf_residual26=old))
            sim=SimpleNamespace(n=1536,sub=sub,solver=solver,route="low_first",private_quota=t.full((3,),q))
            with patch.object(width02,"api",return_value=new):
                unit=width02.Width(sim,None,q)
            unit.activate()
            order=solver.private_order(sim.sub)
            for mode in (3,4,5):
                args=(ct.c_void_p(1),1536,mode,ct.c_void_p(order.data_ptr()),ct.c_void_p(sub.data_ptr()),
                      *[ct.c_void_p(i) for i in range(5,17)],30,ct.c_float(1e-7),ct.c_float(1e-7),ct.c_float(0.),
                      ct.c_void_p(21),ct.c_void_p(22),ct.c_void_p(23))
                self.assertEqual(solver.lib.rf_residual26(*args),0)
                self.assertEqual(len(args),24)
                if mode in (3,4):
                    new.assert_called_with(*args,q)
                else:
                    old.assert_called_once_with(*args)
            unit.restore()
            self.assertIs(solver.lib.rf_residual26,old)
            self.assertIs(solver.private_order,budget27.private_order)
