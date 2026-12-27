"""Control comparison after the original training and judge queue has returned the card."""
import unittest
from tools import rf_dense27 as d, rf_anchor27 as a


class Dense(unittest.TestCase):
    def test_direct_implementation(self):
        plan=d.design()
        self.assertEqual(len(plan),11)
        self.assertEqual(plan[d.MODE]["waves"],[[list(a.IDS)]])
        self.assertEqual(plan[d.MODE]["anchor"],"b2-v8")
        self.assertEqual(plan[d.MODE]["target"],6)
        self.assertEqual([j["step"] for j in plan.values() if j["kind"]=="judge"],list(range(64,513,64)))
        self.assertEqual(plan["report"]["after"],list(plan)[:-1])
        self.assertEqual(d.PRIOR,d.read(a.ROOT/"data/review27/twin27.json")["plan"])

    def test_missing_is_not_a_speedup(self):
        cases={k:dict(available=False) for k in (*d.PEERS,d.MODE)}
        rows=d.comparisons(cases)
        self.assertTrue(all(x["speed_credit"] is None for x in rows.values()))
        self.assertEqual(len(rows),5)
        self.assertIn("NA",d.table(cases,rows))
        self.assertIn("V24_to_joint",rows)
        self.assertNotIn("B2_to_joint",rows)
