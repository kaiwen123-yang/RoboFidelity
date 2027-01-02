from pathlib import Path
import unittest

from tools import rf_support02 as balance


class Baseline(unittest.TestCase):
    def test_exposure_and_critic_scope_unchanged(self):
        seeds=[]
        for k,(i,prior) in balance.BLOCKS.items():
            p=balance.read(Path("data/review02")/(prior+".json"))["plan"]
            tasks=balance.design(i,prior,p)
            self.assertEqual(len(tasks),74)
            self.assertEqual(tasks["control"]["hold"],["../"+prior+"/lanes-complete.json#plan","==",p])
            group=set()
            ready=set()
            for n,j in tasks.items():
                self.assertTrue(j["cpu"])
                self.assertTrue(set(j.get("after",[])+j.get("needs",[]))<=ready)
                ready.add(n)
                if j["kind"]=="g1":
                    self.assertEqual(j["robot"],"g1")
                    self.assertEqual(j["updates"],512)
                    self.assertEqual(j["source"],balance.PARENT)
                    self.assertEqual(j["panels"]["original"],list(balance.first.SCENES))
                    self.assertFalse(set(j["panels"]["fresh"])&set(balance.first.SCENES))
                    self.assertFalse(set(j["panels"]["fresh"])&set(balance.trial.PANELS))
                    group.add(j["seed"])
            self.assertEqual(len(group),12)
            seeds.append(group)
        self.assertFalse(seeds[0]&seeds[1])
        self.assertEqual(seeds[0]|seeds[1],set(balance.first.SEEDS))

    def test_baseline_and_interaction(self):
        cells={k:dict(success=x,unsafe=150-x) for k,x in
               zip(balance.CELLS,(100,111,104,118),strict=True)}
        baselines={"on":dict(success=101,unsafe=62),"off":dict(success=109,unsafe=60)}
        row=balance.contrasts(cells,baselines)
        z=row["success"]
        self.assertEqual(z["original_learning"],-1)
        self.assertEqual(z["modified_learning"],9)
        self.assertEqual(z["static_bias"],8)
        self.assertEqual(z["matched_system"],18)
        self.assertEqual(z["learning_change"],10)
        self.assertEqual(z["testing_if_trained_on"],11)
        self.assertEqual(z["testing_if_trained_off"],14)
        self.assertEqual(z["interaction"],3)
        for v in row.values():
            self.assertEqual(v["interaction"],v["training_if_test_off"]-v["training_if_test_on"])
            self.assertEqual(v["interaction"],v["testing_if_trained_off"]-v["testing_if_trained_on"])
            self.assertEqual(v["matched_system"],v["learning_change"]+v["static_bias"])
