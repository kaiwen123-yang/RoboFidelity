"""Reconcile the historical folder seals and case changes independently of live hosts."""
from pathlib import Path
import json
import tempfile
import unittest
import zipfile
from collections import Counter

from tools import rf_prior27 as prior,rf_basecases27 as cases

BASE=Path(__file__).resolve().parents[1]/"data"


def load(name):
    return json.loads((BASE/name).read_bytes())


class Earlier(unittest.TestCase):
    def test_surviving_payloads(self):
        z=load("review27/predecessor-files.json")
        self.assertEqual(set(prior.SOURCES),{t.removeprefix("p04-dev-") for t in z["sources"]})
        self.assertEqual(z["totals"],prior.reconcile(z,load("review26/p08.json")))
        totals=z["totals"]
        self.assertEqual((totals["tasks"],totals["files"],totals["bytes"]),(702,94953,20352911492))
        self.assertEqual(totals["json_parse_errors"],0)
        self.assertEqual(totals["zip_checks"],28460)

    def test_regular(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp).resolve()
            timeline=p/"items.jsonl"
            timeline.write_bytes(b'{"ok":true}\ninvalid\n')
            result=Counter()
            self.assertEqual(prior.regular(timeline,p,result)[0],timeline.stat().st_size)
            self.assertEqual(result["jsonl_rows"],2)
            self.assertEqual(result["json_parse_errors"],1)
            with zipfile.ZipFile(p/"trace.npz","w") as z:
                z.writestr("a",b"data")
            prior.regular(p/"trace.npz",p,result)
            self.assertEqual(result["zip_entries"],1)

    def test_identity_and_case_coverage(self):
        z=load("review27/platform-cases.json")
        x=load("review27/platform-context.json")
        self.assertEqual(z["context"],cases.sha(BASE/"review27/platform-context.json"))
        self.assertTrue(all(cases.sha(BASE.parent/p)==h for p,h in x["inputs"].items()))
        for name,d in z["results"].items():
            self.assertEqual(len(x["exposure"][name]),96)
            self.assertEqual([v[:2] for v in x["exposure"][name]],[[p,i] for p in z["panels"] for i in range(48)])
            for comp in d.values():
                for r in (comp.values() if "totals" not in comp else [comp]):
                    totals=r["totals"]
                    self.assertEqual(totals[1]-totals[0],totals[3]-totals[2])
                    self.assertEqual(list(map(sum,zip(*r["identities"].values()))),totals)
                    self.assertEqual(len(r["identities"]),12)
                    self.assertEqual(list(map(sum,zip(*r["exposure"]))),[96,*totals[2:4]])
                    for label,index in (("lost",2),("gained",3)):
                        self.assertEqual(sum(r["flips"][label]),totals[index])
        self.assertEqual(z["results"]["panda"]["512"]["fine_vs_control"]["exposure"],
                         [[12,0,12],[41,42,117],[43,114,34]])
        self.assertEqual(z["results"]["g1"]["512"]["fine_vs_control"]["totals"],[780,777,29,26,312,353])
