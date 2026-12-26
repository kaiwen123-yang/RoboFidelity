from pathlib import Path
import collections
import unittest

from tools import rf_hand_gpu26 as run
from tools import rf_dex26 as anchor
from tools import rf_batch26


class HandGPU(unittest.TestCase):
    def test_gates(self):
        jobs=run.jobs(None)
        self.assertEqual(collections.Counter(x["kind"] for x in jobs.values()),dict(physics=2,ppo=20,judge=20))
        seen=set()
        for k,x in jobs.items():
            self.assertTrue(set(x.get("needs",[]))<=seen)
            seen.add(k)
            task=rf_batch26.task(k,x)
            if x["kind"]=="ppo":
                self.assertTrue(task["alone"])
                self.assertEqual(x["needs"],["physics-"+str(x["ms"])])
                self.assertEqual(x["worlds"]*x["updates"]*32,16777216)
                self.assertEqual(x["points"],list(anchor.POINTS))
            if x["kind"]=="judge":
                self.assertEqual(task["lane"],"cpu")
                self.assertEqual(x["panels"][0],anchor.PANEL)
                self.assertNotEqual(*x["panels"])
                self.assertEqual(x["seed"],jobs[x["needs"][0]]["seed"])

    def test_order(self):
        queue=run.jobs(None)
        arms=[[tuple(x[k] for k in ("task","arm","ms")) for x in queue.values()
               if x["kind"]=="ppo" and x["seed"]==seed] for seed in run.SEEDS]
        self.assertEqual(arms[0],arms[1][::-1])
        self.assertEqual({a[0] for a in arms[0]},set(anchor.TASKS))
        self.assertTrue(set(run.SEEDS).isdisjoint(anchor.SEEDS))
