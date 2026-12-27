"""Check the common-readout event bounds against all four-bit assignments of four sets."""
import itertools
import unittest

from tools import rf_forceproof27 as study


class Common(unittest.TestCase):
    def test_exhaustive(self):
        seen = {}
        n = 4
        for a,b,c,d in itertools.product(range(1<<n),repeat=4):
            k = tuple(x.bit_count() for x in (a,b,c,d,a^b,a^c,b^d,c^d))
            seen.setdefault(k,set()).add((a^d).bit_count())
        for k,v in seen.items():
            lo,hi = study.bounds(n,*k)
            self.assertEqual(set(range(lo,hi+1,2)),v)

    def test_inconsistent_intermediate_sets(self):
        self.assertEqual(study.joint(6,3,4,3),(2,1,2,1))
        with self.assertRaisesRegex(ValueError,"incompatible"):
            # A=B=D and A=C, yet there are two C-D disagreements.
            study.bounds(4,1,1,1,1,0,0,0,2)
        for counts in ((3,4,2),(1,1,4),(5,5,4)):
            with self.assertRaises(ValueError):
                study.joint(6,*counts)

    def test_better_against_itself_can_be_worse_for_the_original(self):
        # Reference changes from {0,1} to {2,3}. The test changes from {0} to {2,3}.
        self.assertEqual(study.bounds(4,2,2,1,2,4,1,0,3),(4,4))
