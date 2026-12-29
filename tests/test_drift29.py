import unittest
from tools import rf_drift29 as d


class Diagnostics(unittest.TestCase):
    def test_design(self):
        plan=d.design()
        done=set()
        for k,j in plan.items():
            self.assertTrue(set(j.get('needs',[])+j.get('after',[]))<=done)
            done.add(k)
        for method,(version,bits) in d.MODES.items():
            for k in [f"trace-{method}-{u}" for u in (1,2,3)]+[f"p{i}-{method}" for i in (1,2)]:
                self.assertEqual((plan[k]['python'],plan[k]['bits']),('py'+version,bits))
        self.assertEqual({b for v,b in d.MODES.values() if v=="40"},{2,3,6,7})
        self.assertEqual(plan['report']['after'],list(plan)[:-1])

    def test_first_physical_difference_kept(self):
        a=dict(initial=1,frames=[dict(input=1,q=1),dict(input=2,q=2)],rng=1,
               actual_bits=2,tensors=[0,1],post=7)
        b=dict(a,frames=[dict(input=1,q=0),dict(input=3,q=4)],tensors=[0,2])
        self.assertEqual(d.differences(a,b)['first'],dict(tick=0,fields=['q']))
        self.assertEqual(d.differences(a,b)['tensors'],[1])
        with self.assertRaises(ValueError):
            d.differences(a,dict(b,rng=4))
