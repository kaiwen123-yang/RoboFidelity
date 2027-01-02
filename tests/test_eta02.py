import unittest
from collections import defaultdict

from tools import rf_eta02 as e


class Forecast(unittest.TestCase):
    def test_calibrators(self):
        recent=defaultdict(dict)
        hist={"B0":37000.,"B1":8100.,"V24":4700.,"judge":275.,"signal":1250.,"dynamic":1520.}
        self.assertLess(e.rate("roster02",dict(kind="v3",layout="V24"),hist,recent),
                        e.rate("single02",dict(kind="v3",layout="B0"),hist,recent))
        recent["lean02"][("judge",)]=[260.,270.,280.]
        self.assertEqual(e.rate("arena02",dict(kind="judge"),hist,recent),273.)
        j=dict(kind="train",robot="panda",arm="paired")
        recent["cross02"][("train","panda","mixed")]=[80.,100.]
        self.assertAlmostEqual(e.rate("shadow02",j,hist,recent),109.8)

    def test_parallel_lanes_then_terminal(self):
        j={"a":{},"b":{},"c":{"needs":["a"]},"report":{"after":["b","c"]}}
        cost={"a":2.,"b":4.,"c":5.,"report":1.}
        self.assertEqual(e.eta.simulate(list(j),j,{},cost,2,6.,0.),14.)
        self.assertEqual(e.eta.simulate(list(j),j,{k:{"state":"done"} for k in j},cost,2,6.,0.),0.)
