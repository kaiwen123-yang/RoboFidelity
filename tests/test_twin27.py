"""Tied action tests, asymmetric tier selection and rejection of a faster but altered replay."""
from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch
import importlib.util
import unittest

from robofidelity import router27
from tools import rf_twin27 as worker
from robofidelity import twin27 as m


class Trial(unittest.TestCase):
    def test_order_and_selection(self):
        order=worker.design({})
        self.assertEqual(len(order),19)
        self.assertEqual(list(order)[:-1],order["report"]["after"])
        controls=[r for r in order.values() if r["kind"]=="pair"]
        self.assertEqual([(r["width"],r["teacher"]) for r in controls[:6]],
                         [(r["width"],r["teacher"]) for r in controls[:5:-1]])
        rows=[m.cycle(m.MODES,i) for i in range(6)]
        self.assertTrue(all(set(z)==set(m.MODES) for z in zip(*rows)))
        pairs=Counter((a,b) for z in rows for a,b in zip(z,z[1:]))
        self.assertEqual(len(pairs),30)
        self.assertEqual(set(pairs.values()),{1})
        self.assertEqual(m.cycle(m.MODES,12,True),rows[0][::-1])
        with self.assertRaises(ValueError):
            m.cycle(("x","x"),0)
        with m.profiles():
            counts=(0,1,63,64,65,127,128,129,255,256,257,511,512,513,1024)
            self.assertEqual([router27.dispatch_capacity(n,router27.PROFILES["narrow"]) for n in counts],
                             [64,64,64,64,128,128,128,256,256,256,512,512,512,512,512])
        self.assertNotIn("narrow",router27.PROFILES)

    def test_complete_negative_and_missing(self):
        def row():
            return dict(eligible=True,input_sha256="same",methods=m.MODES,
                outputs={k:k for k in m.MODES},matched={k:True for k in m.MODES},
                totals={k:dict(total_s=9 if k=="fine" else 9.7 if k=="two" else 10) for k in m.MODES})
        samples={k:row() for k in worker.design({}) if k.startswith("pair-")}
        q=worker.compare(samples)
        self.assertTrue(q["complete"] and q["eligible"])
        self.assertEqual(q["consider"],["fine"])
        x=samples["pair-1-24-noA"]
        x["outputs"]["fine"]="different"
        self.assertFalse(worker.compare(samples)["eligible"])
        x["input_sha256"]="other"
        self.assertFalse(worker.compare(samples)["complete"])
        self.assertFalse(worker.compare({})["complete"])

    @unittest.skipUnless(importlib.util.find_spec("torch"),"D54 CPU preflight")
    def test_complementary_rows_and_guarded_replacement(self):
        import torch as t
        t.set_num_threads(1)
        n=512
        sub=t.where(t.arange(n)%4==0,10,2).int()
        def make_values():
            return dict(q=t.zeros(n,19),v=t.zeros(n,18),u=t.zeros(n,12),wrench=t.zeros(n,2,6),
                        warm=t.zeros(n,18),time=t.zeros(n),over=t.zeros(n,dtype=t.int32),
                        xy=t.zeros(10,n,2),pos=t.zeros(10,n,2),trace=t.zeros(10,n,4))
        def pathway(val):
            x=make_values()
            for key in ("q","v","warm",*m.SENSORS):
                x[key].fill_(val)
            x["time"].add_(.02)
            x["wrench"][:,1,2]=-t.zeros(n)  # The physical assignment is minus the applied downforce.
            x["flags"]=t.full((n,),32 if val==2 else 0,dtype=t.int32)
            return x
        def solvers():
            fields=dict(it=t.empty_like(sub),clear=t.empty(n),flags=t.empty_like(sub),
                        peak=t.zeros(n),reached=t.zeros_like(sub),log=[],n=n)
            stream=SimpleNamespace(wait_stream=lambda x:None)
            def engine(k,b):
                return SimpleNamespace(n=b,sub=k,wp=SimpleNamespace(ScopedStream=lambda *a,**kw:nullcontext()))
            s=SimpleNamespace(**make_values(),n=n,neutral=t.zeros(12),scale=t.ones(12),lo=-1.,hi=1.,
                branch=stream,wp_branch=None,sub=sub.clone(),solver=SimpleNamespace(**fields),
                force_ids=[],trunk=1,ledger=[],queued=[],calls=[],pre=sub.clone(),padding={},
                resources={k:{b:(engine(k,b),None) for b in m.PROFILES["narrow"]} for k in (10,2)})
            s.carry=lambda:{k:getattr(s,k) for k in ("q","v","u","wrench","warm","time")}
            ordinary=SimpleNamespace(general={k:engine(k,n//4 if k==10 else 3*n//4) for k in (10,2)},
                                     padding={10:None,2:None})
            def run(ids,plant,*args):
                self.assertTrue(bool((sub[ids]==plant.sub).all()))
                for a in (s.next_q,s.next_v,s.next_warm):
                    a[ids]=2.
                for a in (s.xy,s.pos,s.trace):
                    a[:,ids]=2.
                return [t.tensor(False)]
            s._run=run
            return s,ordinary,stream

        for mode,k in m.HALF.items():
            s,g,stream=solvers()
            frame=m.capture(s,t.zeros(n,12),t.zeros(n),t.zeros(n))
            high=(sub==k)
            ids=high.nonzero().flatten()[:67]
            nominal=pathway(1)
            generic=pathway(2)
            for key in ("q","v","warm"):
                nominal[key][ids]=2.
            for key in m.SENSORS:
                nominal[key][:,ids]=2.
            nominal["flags"][ids]=16
            def solve(obj,keep,order,down):
                self.assertEqual(keep,k)
                self.assertTrue(t.equal(sub[order.long()],sub.sort(descending=True).values))
                for a in (obj.next_q,obj.next_v,obj.next_warm):
                    a[high]=1.
                for a in (obj.xy,obj.pos,obj.trace):
                    a[:,high]=1.
                return t.where(high,0,32).int()
            with patch.object(m,"solve_one_tier",solve),patch.object(t.cuda,"stream",lambda z:nullcontext()), \
                 patch.object(t.cuda,"current_stream",lambda:stream),m.profiles():
                y,z=m.execute(mode,s,g,frame,iter((1.,1.1)).__next__,ids.tolist())
            ref=m.splice(nominal,generic,sub,mode)
            self.assertIsNone(m.mismatch(ref,y))
            self.assertEqual(z["ordinary_worlds"],n-int(high.sum())+67)
            self.assertEqual(z["slots"],n-int(high.sum())+128)
            self.assertEqual(z["invocations"],2)
            self.assertEqual(m.signature(ref),m.signature(y))
            y["wrench"][0,1,2]=0.
            self.assertEqual(m.mismatch(ref,y)["field"],"wrench")
            y["wrench"][0,1,2]=-0.
            y["trace"][1,0,1]+=.1
            self.assertEqual(m.mismatch(ref,y)["field"],"trace")
            self.assertNotEqual(m.signature(ref),m.signature(y))
            with self.assertRaises(ValueError):
                m.capture(s,t.ones(n),t.ones(n),t.ones(n))
