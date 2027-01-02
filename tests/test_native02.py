import unittest
from tools import rf_native02 as n


class NativeCredit(unittest.TestCase):
    def test_dependency_graph(self):
        for robot,old in n.BATCHES.values():
            plan=n.design(robot,old,"a"*64)
            self.assertEqual(len(plan),821 if robot=="go" else 413)
            self.assertEqual(len(plan["check"]["needs"]),1)
            seen=set()
            for name,j in plan.items():
                self.assertTrue(j["cpu"])
                self.assertTrue(set(j.get("needs",[])+j.get("after",[]))<=seen)
                if j["kind"]=="branch":
                    self.assertIn("check",j["needs"])
                    self.assertEqual(j["points"],[16,32])
                    self.assertEqual(j["updates"],32)
                    self.assertEqual(j["python"],"py40" if robot=="go" else "py42")
                    self.assertEqual(plan[j["state"]]["seed"],j["seed"])
                if j["kind"]=="pair":
                    self.assertEqual(set(n.model.ARMS),{plan[k]["arm"] for k in j["needs"]})
                seen.add(name)
            self.assertEqual(len(plan["report"]["after"]),len(plan)-1)

    def test_distinct_scenes_and_draws(self):
        self.assertFalse(set(n.PANELS)&set(n.sim.HAND_TEST))
        self.assertFalse(set(n.PANELS)&set(n.hand.PANELS))
        for i in range(3):
            old={row[i] for row in n.sim.GO_TEST}
            for row in n.OFFSETS:
                self.assertNotIn(row[i],old)
                self.assertIn(row[i],range(32))
        for robot,old in n.BATCHES.values():
            p=n.design(robot,old,"a"*64)
            branches=[row for row in p.values() if row["kind"]=="branch"]
            for a in ("roster","order","noise"):
                self.assertEqual(len({n.sim.stream(j,a,1) for j in branches}),
                                 4*len(n.study.SEEDS[robot]))
