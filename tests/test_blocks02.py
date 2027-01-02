from pathlib import Path
import unittest

from tools import rf_blocks02 as audit

try:
    import numpy as np
except ImportError:
    np=None


class NativePairs(unittest.TestCase):
    def test_case_numbers_roundtrip_and_failures(self):
        bits=[n in {0,12,50,137,191} for n in range(192)]
        self.assertEqual(audit.decode(audit.pack(bits)),sum(1<<i for i,x in enumerate(bits) if x))
        with self.assertRaises(ValueError):
            audit.decode("01")
        with self.assertRaises(ValueError):
            audit.pack(bits[:-1])
        row=[dict(result=dict(scenario=i,success=1,unsafe=3,hold=[10]+[0]*47,
                 step_ms=1,trials=48,cumulative_reward=1.),failed_at=[-1,21,22,27]+[-1]*44,
                 strength=[65.,125.,126.]+[0.]*45) for i in audit.first.SCENES]
        z,(_,b)=audit.raw("g1",row)
        self.assertEqual(z["failed"],[4,4,4])
        self.assertEqual([audit.decode(v).bit_count() for v in b],[184,4,4])
        row[1]["failed_at"][1]=-1
        with self.assertRaises(ValueError):
            audit.raw("g1",row)

    @unittest.skipIf(np is None,"NumPy")
    def test_signed_swaps_cannot_be_hidden_in_net_totals(self):
        def mask(*ids):
            return audit.pack([i in ids for i in range(192)])
        rows={str(s):{"a":dict(success=mask(0,48)),"b":dict(success=mask(0,100))}
              for g in audit.GROUPS for s in g}
        z=audit.detail(rows,"a","b","success",[mask(0),mask(48),mask(100)])
        self.assertEqual(z["net"],0)
        self.assertEqual((z["additional"],z["removed"]),(24,24))
        self.assertEqual(z["by_block"],[0,0])
        self.assertEqual(z["by_panel"],[0,24,-24,0])
        self.assertEqual(z["higher_equal_lower"],[0,24,0])
        self.assertEqual(z["drop_one_range_pp"],[0.,0.])
        self.assertEqual(z["pp"]["identities"],24)

    def test_evidence_and_block_order(self):
        folder=Path(__file__).resolve().parents[1]/"data/review02"
        ledger=audit.read(folder/"cross-cases.json")
        reported=audit.read(folder/"cross-cases-summary.json")
        self.assertEqual(ledger["owners"]["cross02"]["plan"],audit.read(folder/"cross02.json")["plan"])
        self.assertFalse(ledger["matched"])
        for r,data in ledger["study"].items():
            self.assertEqual(set(data["per_identity"]),set(map(str,audit.first.SEEDS)))
            for i,block in enumerate(audit.GROUPS):
                original=audit.read(folder/f"first-signal-{i}.json")[r]["behavior"]
                self.assertEqual(original["seeds"],list(block))
                for s in block:
                    for method,row in data["per_identity"][str(s)].items():
                        other=original["trajectories"][method][str(s)]
                        for field in audit.FIELDS:
                            self.assertEqual(audit.decode(row[field]).bit_count(),other[field])
                        self.assertEqual([row["time"],row["steps"]],[other["time"],other["steps"]])
            self.assertIsNone(reported[r]["formal_speedup"])
        g1=ledger["study"]["g1"]
        self.assertEqual(audit.decode(g1["basics"]["ankle"]["success"]).bit_count(),120)
        self.assertEqual(max(audit.decode(a["success"]).bit_count()
                             for row in g1["per_identity"].values() for a in row.values()),118)
        if np is not None:
            got=audit.summarize(ledger)
            for r,value in got.items():
                self.assertEqual(value["totals"],reported[r]["totals"])
                for key,q in value["contrasts"].items():
                    for m in audit.FIELDS:
                        saved=reported[r]["contrasts"][key][m]
                        self.assertEqual(saved["by_panel"],q[m]["by_panel"])
                        self.assertEqual(saved["by_block"],q[m]["by_block"])
                        self.assertAlmostEqual(saved["pp"]["estimate"],q[m]["pp"]["estimate"])
                        np.testing.assert_allclose(saved["pp"]["interval95"],q[m]["pp"]["interval95"],atol=1.e-10)
