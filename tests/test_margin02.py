import unittest
from tools import rf_margin02 as paired


class Margins(unittest.TestCase):
    def test_unchanged_identity_denominators(self):
        d=paired.ROOT/"data/review02"
        source=paired.read(d/"old-margins.json")
        records=source["source"]
        old=paired.read(d/"observed.json")["all_40"]
        self.assertEqual(set(records),{paired.BASE,paired.STRONG,*old.keys()})
        for name,r in records.items():
            self.assertEqual(sorted(r["actors"]),paired.SEEDS)
            batch=name.split("/")[0]
            self.assertEqual(paired.read(d.parent/f"review{batch[-2:]}/{batch}.json")["plan"],r["plan"])
            if name in old:
                self.assertEqual(list(map(sum,zip(*r["actors"].values(),strict=True))),
                                 [old[name][k] for k in ("strict","falls","confirmed","retained")])
        self.assertEqual(max(old,key=lambda k:old[k]["strict"]),"guard30/either64")
        self.assertEqual(max((k for k in old if old[k]["falls"]<=3019),key=lambda k:old[k]["strict"]),
                         "guard30/fade64")
        try:
            import numpy as np
        except ImportError:
            return
        m=paired.details(records)
        for name,v in m["results"].items():
            for k,q in v.items():
                target=source["summary"]["results"][name][k]
                self.assertEqual(q["total"],target["total"])
                self.assertEqual(q["positive"]+q["zero"]+q["negative"],24)
                np.testing.assert_allclose(q["paired"]["interval95"],target["paired"]["interval95"],atol=1.e-9)
        self.assertIsNone(m["formal_speedup"])
