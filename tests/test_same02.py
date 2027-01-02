import unittest

from tools import rf_same02 as m


class SameActionTest(unittest.TestCase):
    def test_all_compared_with_their_own_parent_and_random_history(self):
        for robot,prior in m.BATCH.values():
            jobs=m.design(robot,prior,"test")
            old=m.n.design(robot,"previous","prior")
            self.assertEqual(len(jobs),580 if robot=="go" else 292)
            seen=set()
            for key,j in jobs.items():
                self.assertTrue(j["cpu"])
                self.assertTrue(set(j.get("after",[])+j.get("needs",[]))<=seen)
                seen.add(key)
                if j["kind"]=="matched":
                    self.assertTrue(j["compare"] in old)
                    prev=old[j["compare"]]
                    self.assertEqual(prev["arm"],"random")
                    for field in ("seed","future","order","state","age","phase","points","updates"):
                        self.assertEqual(j[field],prev[field])
                    if j["mode"]!="neutral8":
                        self.assertEqual(jobs[j["needs"][0]]["mode"],"neutral8")
                if j["kind"]=="pair":
                    self.assertEqual(len(j["needs"]),len(m.MODES))
                    self.assertEqual({jobs[t]["mode"] for t in j["needs"]},set(m.MODES))

    def test_extra_cost(self):
        self.assertEqual(m.n.rule.steps("go"),655360)
        self.assertEqual(m.n.rule.steps("hand"),389120)
        self.assertAlmostEqual(8*10240/m.n.rule.steps("go"),.125)
        self.assertAlmostEqual(8*10240/m.n.rule.steps("hand"),4/19)
