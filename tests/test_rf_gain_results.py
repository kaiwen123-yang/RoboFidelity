"""Validate the published multi-order and full-list summaries without the external model weights."""
from pathlib import Path
import unittest

from tools.rf_gain_report import BASE,TEST,NEW,ARM,bits,classify,load,digest,paired
from tools.rf_gain_queue import tasks,key

class Results(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(bits("f000"*32),[0xf000]*32)
        for blob in ("f000"*31,"f000"*31+"7000","ff00"*32):
            with self.assertRaises(ValueError):
                bits(blob)

    def test_direction(self):
        r=classify([(8445,1.,1.),(8445,0.,1.),(8446,-1.,-1.),(8446,-1.,0.)])
        self.assertEqual(r["n"],3)
        self.assertEqual(r["balanced"],.875)
        self.assertAlmostEqual(r["accuracy"],2.5/3)

    def test_halves(self):
        rows=[]
        for s in TEST:
            x=[[.1,0.,.1,0.]]*3+[[.5,0.,.5,0.]]*3
            y=[[.4,0.,.4,0.]]*6
            rows.append(dict(seed=s,metrics=dict(x=x,y=y)))
        result=paired(rows,"x","y")
        self.assertEqual(result["wins"],4)
        self.assertEqual(result["both_halves"],0)
        self.assertEqual(result["half_flip"],4)

    def test_finished(self):
        summary=load(BASE/"summary.json")
        self.assertEqual(len(summary["orders"]),6)
        self.assertFalse(set(summary["orders"])&set(summary["fit"]))
        for role in ("hold","score","closed"):
            row=load(BASE/(role+".json"))
            self.assertEqual(row["failed"],[])
            self.assertEqual(set(row["records"]),{key(*v) for v in tasks("score")})
            self.assertEqual(row["design"],digest(BASE/"design.json"))
        locations=load(BASE/"locations.json")
        for k,r in summary["axes"].items():
            self.assertEqual(r["volatility"]["count"],1920)
            self.assertEqual(r["interaction"]["count"],960)
            self.assertEqual((r["frozen"]["n"],r["closed"]["n"]),(120,60))
            self.assertEqual(set(r["frozen"]["metrics"]),set(ARM)|{"random"})
            self.assertEqual(locations[k]["totals"]["rows"],61440)
            for scope in ("frozen","closed"):
                for m in NEW:
                    for opponent in ("event","td"):
                        p=r[scope]["paired"][m+"-"+opponent]
                        self.assertEqual(p["wins"]+p["losses"]+p["ties"],r[scope]["n"])
                        self.assertLessEqual(p["both_halves"],p["wins"])
                        self.assertEqual(set(p["by_seed"]),set(map(str,TEST)))

    def test_followup(self):
        exact=load(BASE/"enumeration.json")
        self.assertEqual(len(exact),4)
        for record in exact.values():
            self.assertEqual(record["outcomes"]["offline_best"]["rank"][0],1)
            self.assertEqual(record["outcomes"]["best_first3"]["first_rank"][0],1)
            self.assertEqual(record["outcomes"]["best_last3"]["last_rank"][0],1)
            self.assertEqual(record["better_than_home"]+1,record["outcomes"]["base"]["rank"][0])
        extra=load(BASE/"replication.json")
        for k in ("N","L"):
            self.assertEqual(len(extra[k]["physics"]["event"]["by_seed"]),6)
            self.assertLessEqual(extra[k]["physics"]["event"]["wins"],30)

if __name__=="__main__":
    unittest.main()
