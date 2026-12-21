import unittest
from robofidelity import cost21 as grid,cost_plan as plan,private21 as policy


class CostGate(unittest.TestCase):
    def test_recorded_costs(self):
        from tools import rf_cost_check as audit
        audit.check(audit.ROOT/"data/cost21")

    def test_balance(self):
        for window in (1,2,4):
            for left in range(1,window+1):
                vals=policy.legal(window,left)
                self.assertEqual({sum(r) for r in vals},set(range(window+1)))
                self.assertTrue(all(len(r)==left and max(r)<=window for r in vals))
        self.assertEqual(sorted(set(grid.WIDTHS)|set(range(2176,4096,128))),list(policy.WIDTHS))

    def test_gaps(self):
        v={k:dict(paired_ms=20.) for k in policy.WIDTHS}
        v[0]["paired_ms"]=10.
        self.assertEqual(policy.relative_cost(v),[.75,1.,1.,1.,1.])
        v[1024]["paired_ms"]=0.
        with self.assertRaises(AssertionError):policy.relative_cost(v)

    def test_selector(self):
        def rows(cost):
            return [dict(part="fit",k=128,ms={"two":13,"pack":x,"dual":10}) for x in cost]
        self.assertEqual(grid.freeze(rows([9,9,9,10]))["route"],"pack")
        self.assertEqual(grid.freeze(rows([9,9,10,10]))["route"],"dual")
        self.assertEqual(grid.freeze(rows([9.99]*4))["route"],"dual")
        wrong=rows([8]*4)
        wrong[-1]["part"]="test"
        with self.assertRaises(AssertionError):grid.freeze(wrong)
        score=grid.heldout({"128":{"route":"dual"}},wrong[-1:])
        self.assertEqual(score["strongest"],"pack")
        self.assertLess(score["saving_pct"],0)

    def test_design(self):
        pilot=plan.pilot()
        jobs=plan.screen()
        self.assertEqual((len(pilot),len(jobs)),(6,64))
        self.assertEqual(len(set(plan.SCREEN)),32)
        self.assertEqual([k[3:] for k in jobs if k.startswith("s1-")],
                         [k[3:] for k in jobs if k.startswith("s2-")][::-1])
        for k in plan.SCREEN:
            ref=plan.twin(k)
            if ref:
                self.assertEqual(jobs["s1-"+ref]["arm"],jobs["s1-"+k]["arm"])
        self.assertEqual(len({s for v in jobs.values() for s in v["seeds"]}),16)
        self.assertEqual(len(set(pilot["pilot-peers"]["seeds"])&set(pilot["pilot-auto"]["seeds"])),4)

    def test_conditional(self):
        def block():
            return dict(times={k:100 for k in plan.SCREEN},proofs={k:dict(exact=True) for k in plan.SCREEN},
                        off_quota={k:10 for k in plan.SCREEN},cost_changes={k:1 for k in plan.SCREEN})
        a,b=block(),block()
        proxy=dict(uniform=.3,methods={k:dict(proxy=.28) for k in policy.POLICIES})
        def choose():return plan.select([a,b],proxy,-1.)
        self.assertFalse(plan.expand(choose()))
        a["times"]["fast_shape"]=80
        self.assertFalse(plan.expand(choose()))
        b["times"]["fast_shape"]=90
        self.assertEqual(choose()["winner"],"fast_shape")
        expansion=plan.expand(choose())
        self.assertEqual(len(expansion),22)
        self.assertEqual(expansion["q1-best"]["kernel"],"shape")
        self.assertEqual(expansion["q1-twin"]["arm"],expansion["q1-best"]["arm"])
        b["cost_changes"]["fast_shape"]=0
        self.assertFalse(plan.expand(choose()))
        b["cost_changes"]["fast_shape"]=1
        a["proofs"]["fast_shape"]["exact"]=False
        self.assertFalse(plan.expand(choose()))
        a["times"]["fine_rn"]=b["times"]["fine_rn"]=80
        self.assertEqual(len(plan.expand(choose())),10)
        b["proofs"]["fine_rn"]["exact"]=False
        self.assertFalse(plan.expand(choose()))


if __name__=="__main__":unittest.main()
