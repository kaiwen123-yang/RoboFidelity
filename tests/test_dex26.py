import importlib.util
from pathlib import Path
import unittest

from tools import rf_dex26 as d


class HandLearning(unittest.TestCase):
    def test_design(self):
        jobs=d.jobs(None)
        self.assertEqual(len(jobs),51)
        for k in d.TASKS:
            controls=[name for name,j in jobs.items() if j["task"]==k and j["kind"]=="passive"]
            self.assertEqual(controls,["zero-"+k])
            for seed in d.SEEDS:
                rows=[r for key,r in jobs.items() if r["task"]==k and r["kind"]=="learn" and r["seed"]==seed]
                self.assertEqual(sorted(x["dt"] for x in rows),[2,5])
                self.assertTrue(all(x["cpu"] and x["worlds"]==32 and x["points"][-2:]==[448,512]
                                    and x["needs"]==controls and x["panel"]==d.PANEL for x in rows))
        self.assertNotIn(d.PANEL,d.SEEDS)

    @unittest.skipUnless(importlib.util.find_spec("torch"),"needs torch")
    def test_rotation(self):
        import torch as t
        from robofidelity import dex26 as h
        a=t.tensor([[.5,0.,0.],[0.,.2,0.],[0.,0.,-.9]])
        target=h.quaternion(a)
        init=t.tensor([1.,0.,0.,0.]).expand_as(target)
        self.assertTrue(t.allclose(h.error(target,init),a,atol=2e-6))
        self.assertTrue(t.allclose(h.error(-target,init),a,atol=2e-6))
        self.assertTrue(t.allclose(h.error(target,target),t.zeros_like(a),atol=2e-6))

    @unittest.skipUnless(importlib.util.find_spec("mujoco") and importlib.util.find_spec("torch"),"native hand")
    def test_fixed_scenes(self):
        import torch as t
        from robofidelity import dex26 as h
        t.set_num_threads(1)
        for task in h.TASKS:
            a=h.Scene(h.Native(4,2.),task,2680099,False)
            b=h.Scene(h.Native(4,5.),task,2680099,False)
            self.assertTrue(t.equal(a.observe(),b.observe()))
            self.assertTrue(t.equal(a.targets,b.targets))
            self.assertTrue(t.equal(a.push,b.push))
            old=a.targets[1:].clone()
            a.reset(t.tensor([True,False,False,False]))
            self.assertTrue(t.equal(old,a.targets[1:]))
            net=h.Agent(t.device("cpu"),2680099)
            z=h.digest(net.actor.state_dict())
            net.update(net.collect(a))
            self.assertNotEqual(z,net.snapshot()["actor_hash"])
            self.assertTrue(all(int(x["step"])==16 for x in net.opt.state.values()))
