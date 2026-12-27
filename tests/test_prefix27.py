"""Use an independent CPU recurrence to exercise hot starts and repeated fork/reset boundaries."""
import importlib.util
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from robofidelity import fork27 as fork,prefix27 as book
from tools import rf_prefix27 as worker


class Prefix(unittest.TestCase):
    def test_route(self):
        with patch("tools.rf_e26.sha",return_value="fixture"):
            jobs=worker.jobs(Path("."))
        self.assertEqual(len(jobs),8)
        self.assertEqual(list(jobs)[:-1],jobs["report"]["after"])
        for i in (1,2):
            rows=[v["scheme"] for k,v in jobs.items() if v.get("block")==i]
            self.assertEqual(tuple(rows),book.MODES if i==1 else book.MODES[::-1])
        for k,v in jobs.items():
            if k.startswith("eval-"):
                self.assertEqual(v["needs"],["schedule"])
                self.assertEqual(v["python"],"py40")
                self.assertEqual(v["mode"],"captured")
        for k,h in worker.PINS.items():
            self.assertEqual(worker.sha(worker.ROOT/k),h,k)

    def test_fair_baseline(self):
        def trial(t):
            return dict(eligible=True,matched=72,first=[],process_s=t)
        rows={f"eval-{i}-{m}":trial(t) for i in (1,2) for m,t in zip(book.MODES,(100,95,83))}
        self.assertEqual(worker.select(rows)["choice"],"group")
        rows["eval-2-group"].update(eligible=False,matched=71,first=["mismatch"])
        self.assertEqual(worker.select(rows)["choice"],"full")
        self.assertFalse(worker.select(rows)["eligible"])
        rows["eval-2-head"]["process_s"]=92
        self.assertFalse(worker.select(rows)["eligible"])
        rows["eval-1-head"]["process_s"]=94
        self.assertEqual(worker.select(rows)["choice"],"head")
        del rows["eval-2-full"]
        self.assertIsNone(worker.select(rows)["choice"])
        self.assertFalse(worker.select({})["eligible"])

    @unittest.skipUnless(importlib.util.find_spec("torch"),"Torch test runs on D54 CPU")
    def test_full_state(self):
        import torch as t
        t.set_num_threads(1)

        class Toy:
            def __init__(self,n,cfg):
                self.wp=SimpleNamespace(count=0,sample={"f":t.zeros(10,n,1)},warn=t.zeros(10,n,dtype=t.int32))
                for key in ("q","v","u","wrench","warm","time","acc","warning"):
                    setattr(self,key,t.zeros(n,1))
                self.initial=self.neutral=self.lo=self.hi=None

            def reset(self,mask):
                for x in fork.carry(self).values():
                    x[mask]=0.

            def step(self,a,bias,down):
                self.wp.count=10
                self.u.copy_(a)
                self.acc.copy_(a+bias[:,None]+down[:,None]+self.warm/8)
                self.time.add_(1)
                self.v.add_(self.acc)
                self.q.add_(self.v)
                self.wrench.copy_(a*4)
                self.warm.copy_(self.acc/4)
                self.warning.copy_(self.wrench+self.time)
                self.wp.sample["f"].copy_(self.q[None]+t.arange(10)[:,None,None])
                self.wp.warn.copy_(self.warning[:,0].to(t.int32)[None])
                return self.time,self.warning,self.warm

        for mode in ("group","head"):
            s=fork.Forked(mode,1,{},maker=Toy)
            ref=Toy(s.n,{})
            actor=t.arange(s.n)
            world=actor%384
            lab=actor//384
            age=t.tensor([book.interval(int(w))[1] for w in world])
            reset=t.ones(s.n,dtype=t.bool)
            s.reset(reset)
            ref.reset(reset)
            s.q[:,0]+=world
            ref.q[:,0]+=world
            s.v[:,0]-=world%7
            ref.v[:,0]-=world%7
            for i in range(600):
                # Inputs become different only when the specified panel command does.
                command=t.where(i<age,0,t.where(i<age+30,lab.clamp_max(1),lab))
                x=(command+world%5+i%9).float()[:,None]
                load=(world%3).float()
                out=s.step(x,load,load*.5)
                target=ref.step(x,load,load*.5)
                self.assertTrue(all(fork.equal_bits(a,b) for a,b in zip(out,target)))
                for k,v in s.inputs(ref).items():
                    self.assertTrue(fork.equal_bits(v,s.samples[k][10*i:10*i+10]))
                if i in (0,184,185,214,243,244,264,294,295,460,599):
                    done=(world+command)%7==0
                    s.reset(done)
                    ref.reset(done)
                self.assertTrue(fork.equal_bits(s.q,ref.q) and fork.equal_bits(s.v,ref.v))
            self.assertEqual(s.physical,book.budget(mode,1)["work"])
            for k,z in fork.carry(s.plants[-1]).items():
                self.assertTrue(fork.equal_bits(z.index_select(0,s.expand[-1]),fork.carry(ref)[k]))
            self.assertFalse(fork.equal_bits(t.tensor([-0.]),t.tensor([0.])))
        unit=fork.Forked("head",1,{},maker=Toy,record=False)
        bad=t.zeros(unit.n)
        bad[-1]=1
        with self.assertRaisesRegex(ValueError,"unequal shared inputs"):
            unit.collapse(bad)
