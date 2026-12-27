"""Finite-identity recombination is a counting exercise, not an additional training trial."""
import itertools
from math import comb
import unittest

from tools import rf_sensitivity27 as w


class Sensitivity(unittest.TestCase):
    def test_shared_identities(self):
        groups=[[(1,1),(0,1),(1,0),(0,0)],[(1,1),(1,0),(0,0)]]
        for k in (1,2,3,4,5):
            z=w.distribution(groups,2,k,("a","b"))
            cases=[]
            for a in itertools.combinations(groups[0],2):
                for b in itertools.combinations(groups[1],2):
                    cases.append("".join(str(int(sum(q)>=k)) for q in zip(*(a+b))))
            self.assertEqual(z["counts"],dict(w.Counter(cases)))
            self.assertEqual(z["total"],len(cases))
            self.assertEqual(z["all"],cases.count("11")/len(cases))
        with self.assertRaises(ValueError):
            w.block([(0,2)],1,2)

    def test_fixed_roster(self):
        d=w.read(w.ROOT/"data/review27/rosters.json")
        self.assertEqual(d["inputs"],[w.sha(w.ROOT/p) for p in ("data/review26/long.json","data/review27/overnight.json")])
        self.assertEqual(d["graph"]["fine"]["common_v3"],[2,3])
        self.assertEqual(d["spin"]["all"],0.)
        self.assertEqual(d["spin"]["total"],400)
        for z in [*d["t6"].values(),d["t7"]]:
            self.assertEqual(z["total"],comb(24,12)**2)
            self.assertEqual(z["total"],sum(z["counts"].values()))
            self.assertLessEqual(z["all"],min(z["both"].values()))
        z=d["t6"]["512"]
        self.assertEqual(z["all"],z["counts"]["111"]/z["total"])
        # A separate hypergeometric convolution recovers every marginal tail exactly.
        for name,v in d["graph"].items():
            a,b=v["n"]
            count=sum(comb(a,i)*comb(24-a,12-i)*comb(b,j)*comb(24-b,12-j)
                      for i in range(a+1) for j in range(b+1) if i+j>=6)
            self.assertEqual(count/z["total"],z["reached"][name])
