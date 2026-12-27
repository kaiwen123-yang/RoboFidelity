"""Check all summarized control denominators and keep changed physics out of timing-only comparisons."""
import unittest
from pathlib import Path
import json
from tools.rf_pool import sha

BASE=Path(__file__).resolve().parents[1]/"data/review27"


def data(name):
    return json.loads((BASE/(name+".json")).read_bytes())


class Core(unittest.TestCase):
    def test_matched_policy_starts(self):
        q=data("native-results")
        s=data("native-traces")
        self.assertEqual(s["inputs"],sha(BASE/"native-results.json"))
        self.assertTrue(q["complete"] and not q["missing"])
        self.assertEqual(s["updates"],9600)
        self.assertEqual(len(q["records"]),48)
        self.assertEqual(s["source"]["states"],{"done":1083})
        for name,row in s["arms"].items():
            results=[r["metrics"][name] for r in q["records"]]
            self.assertEqual(len(results),48)
            self.assertEqual(sum(v["strict"] for v in results),row["strict"])
            self.assertEqual(sum(v["falls"] for v in results),row["falls"])
            self.assertEqual(sum(v["limits"] for v in results),0)
            for item in results:
                high={"high":327680,"low":0}.get(name,81920)
                self.assertEqual(item["world_actions"],high)
                self.assertEqual(item["substeps"],high*100+(327680-high)*20)
        for comparison,d in s["contrasts"].items():
            new,old=comparison.split("-vs-")
            self.assertEqual(sum(map(sum,d["old_to_new"])),2880)
            self.assertEqual(sum(d["gained"])-sum(d["lost"]),s["arms"][new]["strict"]-s["arms"][old]["strict"])
            for field in ("strict","falls"):
                self.assertEqual(sum(d[field][n] for n in ("higher","lower","equal")),24)
                self.assertEqual(sum(sum(z[field]) for z in d["by_subject"].values()),
                                 s["arms"][new][field]-s["arms"][old][field])
        self.assertEqual(s["contrasts"]["energy-vs-periodic"]["strict"]["higher"],9)
        self.assertEqual(s["contrasts"]["energy-vs-periodic"]["strict"]["lower"],10)

    def test_route_and_numerics(self):
        d=data("route-traces")
        r=data("kernels-results")
        self.assertEqual(d["inputs"],sha(BASE/"kernels-results.json"))
        self.assertTrue(all(d["restored"].values()) and r["complete"])
        self.assertEqual(d["selection"],{"strict":"strict-small","seven":"seven-small"})
        self.assertTrue(all(x is None for x in d["repeat_first"].values()))
        for label in ("strict","seven"):
            self.assertIsNone(d["drift"][label+"-small_to_"+label+"-two"]["first"])
        x=d["drift"]["strict-small_to_seven-small"]
        self.assertEqual(x["first"]["step"],1)
        self.assertEqual(x["matching"]["request"],[24]+[0]*11)
        self.assertEqual(sum(x["matching"]["rng"]),288)
        self.assertEqual(sum(x["matching"]["net"]),0)
        for key,row in d["clock"].items():
            for i in (0,1):
                original=r["results"][f"probe-{i+1}-{key}"]
                self.assertEqual(original["loop_s"],row["loop_s"][i])
                totals=d["per_order"][key]
                for a,b in (("launches","launches"),("requested","general"),("padding","padding")):
                    self.assertEqual(sum(v[a] for v in original["tier"].values()),totals[b])
        self.assertAlmostEqual(d["clock"]["seven-small"]["over_general"]["loop_s"],.706245,6)
        self.assertGreater(d["clock"]["strict-two"]["over_general"]["seconds"],1.)
        self.assertEqual(r["results"]["native"]["force_bits"],7680)
        self.assertEqual(round(7680*r["results"]["check-seven-small"]["same_step"]["10"]["fraction"]),313)
