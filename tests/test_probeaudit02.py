import itertools
from pathlib import Path
import unittest

from tools import rf_probeaudit02 as audit

try:
    import numpy as np
except ImportError:
    np=None


class ConditionalPrecision(unittest.TestCase):
    @unittest.skipIf(np is None,"NumPy")
    def test_all_384_observations_per_robot_and_no_transfer_leakage(self):
        from tools import rf_blocks02 as behavior
        data=audit.ROOT/"data/review02"
        inputs=[audit.read(data/f"paired-signal-{i}.json") for i in (0,1)]
        out=audit.summarize(inputs)
        saved=audit.read(data/"probe-risk.json")
        native=audit.read(data/"shadow-cases.json")
        counts=audit.read(data/"shadow-cases-summary.json")
        previous=audit.read(data/"cross-cases.json")
        self.assertEqual(native["owners"]["shadow02"]["plan"],audit.read(data/"shadow02.json")["plan"])
        checked=behavior.summarize(native)
        for robot,r in out["results"].items():
            for z in inputs:
                self.assertEqual(z[robot]["proxy"]["results"]["all"]["unshrunk"]["identities_helped"],0)
            all_rows=r["all"]
            self.assertEqual(all_rows["lower_than_split"],384)
            self.assertEqual(all_rows["segments"],384)
            self.assertEqual(all_rows["k_scenarios"]["2"]["below_energy"],0)
            self.assertAlmostEqual(all_rows["paired_to_energy"]["estimate"],
                                   saved["results"][robot]["all"]["paired_to_energy"]["estimate"])
            for s,arms in native["study"][robot]["per_identity"].items():
                for k,v in previous["study"][robot]["per_identity"][s].items():
                    self.assertEqual(arms[k],v)
                for k in ("success","unsafe"):
                    self.assertEqual(arms["neutral"][k],arms["random"][k])
                self.assertEqual(arms["paired"]["extra"],40960)
            self.assertEqual(counts[robot]["totals"],checked[robot]["totals"])
            for a,t in checked[robot]["contrasts"].items():
                for k in ("success","unsafe"):
                    saved_stat=counts[robot]["contrasts"][a][k]
                    self.assertEqual(saved_stat["net"],t[k]["net"])
                    self.assertEqual(saved_stat["by_block"],t[k]["by_block"])
                    np.testing.assert_allclose(saved_stat["pp"]["interval95"],t[k]["pp"]["interval95"],atol=1.e-10)

    def test_dose_cost(self):
        self.assertEqual(audit.fraction(2),.0125)
        self.assertEqual(audit.fraction(8),.0875)
        self.assertEqual(audit.scale(2),1.)
        self.assertAlmostEqual(audit.scale(8),1/7)
        for k in (1,9,16):
            with self.assertRaises(ValueError):
                audit.scale(k)

    @unittest.skipIf(np is None,"NumPy")
    def test_uniform_union_and_exact_conditional_error(self):
        pop=np.random.default_rng(1203).standard_normal((16,3))
        mu=pop.mean(0)
        total=((pop-mu)**2).sum()/15.
        for k in (2,4,6,8):
            sets=np.array(list(itertools.combinations(range(16),k)))
            observed=((pop[sets].mean(1)-mu)**2).sum(1).mean()
            self.assertAlmostEqual(observed,total*(.5-1/16)*audit.scale(k))
        # Same joint law after forgetting which two units were observed on the expensive path.
        slots=range(6)
        draws={}
        for first in itertools.combinations(slots,2):
            rest=set(slots)-set(first)
            for low in itertools.combinations(rest,2):
                group=tuple(sorted((*first,*low)))
                draws[group]=draws.get(group,0)+1
        self.assertEqual(len(draws),15)
        self.assertEqual(set(draws.values()),{6})
