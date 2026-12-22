"""Offline checks of registration, rejection boundaries, tiled PPO and bit-level diagnostic output."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import unittest
from unittest.mock import patch

from tools import rf_route22 as campaign


class Design(unittest.TestCase):
    def test_order(self):
        rows=list(campaign.jobs())
        self.assertEqual(len(dict(rows)),72)
        for part,n in (("learn",6),("physics",6),("mix",24)):
            f,r=([k[3:]for k,v in rows if v["part"]==part and v["block"]==b] for b in (1,2))
            self.assertEqual(f,r[::-1])
            self.assertEqual(len(f),n)
        self.assertIsNone(campaign.summarize({})["B3_over_B1"])

    def test_numerical_veto(self):
        d={}
        for i in (1,2):
            for mode in ("original","indexed"):
                k=f"r{i}-mix-4096-10-2-{mode}"
                r=dict(mask="m",output=["same"],near_plane=0,saving=.1,wall_median_ms={"indexed":9})
                d[k]=dict(job=dict(part="mix"),exact=True,uniform={"10":[[16]],"2":[[6]]},
                          rows={name:dict(r) for name in ("stride","cluster","early","late")})
        self.assertEqual(len(campaign.summarize(d)["mixed"]),4)
        d[k]["rows"]["late"]["output"]=["different"]
        d[k]["rows"]["stride"]["near_plane"]=1
        self.assertEqual(len(campaign.summarize(d)["mixed"]),2)
        d[k]["exact"]=False
        self.assertFalse(campaign.summarize(d)["mixed"])

    def test_early_handoff(self):
        base=Path("route22")
        with patch.object(campaign,"sha",return_value="a"),patch.object(campaign,"read",return_value={"plan":"a"}):
            with self.assertRaises(ValueError):
                campaign.handoff(base,dict(pins={},inputs={}))

    def test_cuda_body(self):
        files=[(campaign.REPO/"robofidelity"/f).read_text(encoding="utf8")
               for f in ("go2_fast.cu","route22.cu")]
        bodies=[s.split("if (w >= j.n) return;",1)[1].split("\n}",1)[0] for s in files]
        self.assertEqual(*bodies)


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "requires Torch CPU")
class Native(unittest.TestCase):
    def test_schedule_and_first(self):
        import torch as t
        import numpy as np
        from tools.rf_width22 import Trace
        from tools.rf_route_mix22 import masks,permute,difference
        data=np.arange(32768)%4==0
        for n in (4096,16384,32768):
            for mask in masks(n,np.packbits(data).tobytes()).values():
                order=permute(mask)
                self.assertEqual(len(set(order)),n)
                self.assertTrue(mask[order[:n//4]].all())
                self.assertTrue((np.diff(order[n//4:])>0).all())
        r=Trace()
        r.take("1/test",t.zeros(8))
        a=Trace(r)
        x=t.zeros(8);x[2]=-0.
        a.take("1/test",x)
        self.assertEqual(a.result()["first"]["index"],(2,))
        self.assertEqual(difference([t.zeros(8)]*8,[x]*8)["world"],2)

    def test_tile(self):
        import torch as t
        from tools import rf_wide as wide
        from tools.rf_tile22 import install
        t.set_num_threads(1)
        t.manual_seed(81)
        dev=t.device("cpu")
        w=16
        def unit(first,n):
            bank=wide.Bank(n,dev)
            gens=[bank.assign(i,first+i)[0] for i in range(n)]
            return SimpleNamespace(bank=bank,gen=gens,s=n,w=w,device=dev,a=SimpleNamespace(),
                                   sim=SimpleNamespace(scale=t.tensor([.18,.32,.4]*4)))
        ref=[unit(978001,8),unit(978009,8)]
        joined=unit(978001,16)
        update=install(joined)
        rnd=lambda *shape:t.randn(16,32,w,*shape)
        batch=[rnd(45),rnd(12),rnd(),rnd(),rnd(),rnd()>2,rnd()>1,rnd(),rnd(6),rnd(),rnd()]
        with t.no_grad():
            expected=t.cat([p.bank.run("actor",batch[0][8*i:8*i+8,0]) for i,p in enumerate(ref)])
            self.assertTrue(t.equal(expected,joined.bank.run("actor",batch[0][:,0])))
        update(batch)
        for i,p in enumerate(ref):
            wide.Pool.learn(p,[v[8*i:8*i+8] for v in batch])
            for k in ("p","m","v"):
                for x,y in zip(getattr(p.bank,k),getattr(joined.bank,k),strict=True):
                    self.assertTrue(t.equal(x,y[i*8:i*8+8]))
            self.assertTrue(t.equal(p.bank.step,joined.bank.step[i*8:i*8+8]))
            self.assertTrue(all(t.equal(g.get_state(),joined.gen[i*8+j].get_state())
                                for j,g in enumerate(p.gen)))
