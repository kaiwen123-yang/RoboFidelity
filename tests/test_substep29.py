import unittest
from tools import rf_substep29 as d


class Diagnostic(unittest.TestCase):
    def test_pairs(self):
        spec=d.design()
        for key in d.GROUPS:
            a,b=[spec[k] for k in spec["pair-"+key]["needs"]]
            self.assertEqual(dict(a,replicate=2),b)
            self.assertTrue(a["bits"]&2)
            if a["bits"]&4:
                self.assertEqual(a["width"],8)
            self.assertEqual(a["python"],"py"+a["version"])

    def test_first(self):
        a=[dict(tick=i+1,metrics=dict(q=1,force=2)) for i in range(100)]
        b=a.copy()
        b[16]=dict(tick=17,metrics=dict(q=1,force=3))
        b[30]=dict(tick=31,metrics=dict(q=0,force=4))
        self.assertEqual(d.first(a,b),{"force":17,"q":31})
        with self.assertRaises(ValueError):
            d.first(a,b[:-1])
