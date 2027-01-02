from pathlib import Path
from unittest.mock import patch,Mock
from types import SimpleNamespace
import ctypes as ct
import unittest

from robofidelity import packed02 as packed
from tools import rf_compact02 as device


class GridTest(unittest.TestCase):
    def test_all_slots_and_valid_bands(self):
        # The GPU enumerates every world for 20 steps, then 4 distinct steps per fine id.
        for n in (512,1024):
            high=[(i*73+33)%n for i in range(n//4)]
            actual=[packed.coordinates(i,t,high) for i in range(n) for t in range(40)]
            ids=set(high)
            expected={(i,t) for i in range(n) for t in range(100 if i in ids else 20)}
            self.assertEqual(set(actual),expected)
            self.assertEqual(len(expected),len(actual))
        with self.assertRaises(ValueError):
            packed.coordinates(4,1,[1])

    def test_source_math(self):
        x=packed.source()["grid02.cu"]
        self.assertIn("20+4*(band-20)+slot%4",x)
        self.assertEqual(x.count("for(int k=1;k<=15;k++)"),2)
        self.assertEqual(x.count("if(!g && any) atomicOr(flags+i,any);"),2)
        self.assertIn("dim3(n/8,40)",x)
        self.assertIn("dim3(n/8,100)",x)

    def test_gate(self):
        m={"original":[10.,11.],"compact":[9.9,10.5],"reuse":[9.5,11.1]}
        ok=dict.fromkeys(m,True)
        self.assertIsNone(device.select(m,ok))
        m["reuse"]=[9.4,10.6]
        self.assertEqual(device.select(m,ok),"reuse")
        ok["reuse"]=False
        self.assertIsNone(device.select(m,ok))
        v=device.design("ref","fixture",{})
        for h in device.INTERVALS:
            for mode in device.MODES:
                for i in (1,2):
                    self.assertIn(f"p{i}-{mode}-{h}",v[f"gate-{h}"]["needs"])
            self.assertEqual(v[f"selected{h}"]["needs"],[f"gate-{h}"])
        self.assertEqual(v["report"]["after"],list(v)[:-1])

    def test_launch_abi_and_cache(self):
        try:
            import torch as t
        except ImportError:
            self.skipTest("torch required for dispatch")
        for cached in (False,True):
            prior=Mock(return_value=0)
            new=Mock(return_value=0)
            solver=SimpleNamespace(lib=SimpleNamespace(rf_checked26=prior))
            sim=SimpleNamespace(tt=t,sub=t.full((1024,),2,dtype=t.int32),solver=solver)
            sim.sub.reshape(2,512)[:,1::4]=10
            with patch.object(packed,"interface",return_value=new):
                packed.bind(sim,Path("unused"),cached)
            def launch(mode):
                order=solver.private_order(sim.sub)
                args=[ct.c_void_p(99),1024,mode,ct.c_void_p(order.data_ptr()),ct.c_void_p(sim.sub.data_ptr()),
                      *[ct.c_void_p(i) for i in range(5,18)]]
                self.assertEqual(solver.lib.rf_checked26(*args),0)
                return args
            q=launch(5)
            self.assertEqual(new.call_args.args,(q[0],q[1],1,q[3],q[4],q[15],q[14],q[16],q[17]))
            launch(3)
            launch(4)
            launch(5)
            self.assertEqual(sim.grid_counts["orders"],1 if cached else 4)
            sim.sub[0]=10
            launch(5)
            self.assertEqual(sim.grid_counts["original"],1)
            self.assertEqual(new.call_count,2)
            self.assertEqual(prior.call_count,3)
