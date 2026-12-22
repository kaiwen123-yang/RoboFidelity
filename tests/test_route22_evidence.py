"""Check the executed D54 registration and CPU replay evidence without any remote access."""
import hashlib
import json
from pathlib import Path
import unittest

from tools import rf_route22 as route

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/route22"


def read(name):
    return json.loads((DATA/name).read_bytes())


class RouteEvidence(unittest.TestCase):
    def test_manifest(self):
        r=read("registration.json")
        self.assertEqual(r["jobs"],dict(route.jobs()))
        self.assertEqual(r["order"],list(dict(route.jobs())))
        self.assertEqual(r["gpu_after"],["../cross22/bench/lanes-complete.json#plan","==",route.CROSS])
        self.assertIsNone(r["deadline"])
        self.assertEqual(r["inputs"]["next22/device/plan.json"],route.DEVICE)
        self.assertEqual(r["inputs"]["route22/inputs/s1-both.bin"],route.MASK)
        self.assertEqual(r["inputs"]["next22/a/step-cpu.npz"],route.STATE)
        self.assertEqual(set(r["pins"]),set(route.CODE))
        for name,digest in r["pins"].items():
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),digest,name)

    def test_first_block(self):
        d=read("next22-first.json")
        self.assertEqual(d["plan"],route.DEVICE)
        self.assertEqual(len(d["groups"]),13)
        self.assertEqual(d["paired_seeds"],[str(s) for s in range(970001,970009)])
        n=d["updates"]*d["worlds"]*32*len(d["paired_seeds"])
        self.assertEqual(n,d["decisions_per_group"])
        for row in d["groups"].values():
            self.assertEqual(row["flags"]["warned"]/n,row["warned_fraction"])
            self.assertGreater(row["process_s"],row["loop_s"])
        warnings=[d["groups"]["b1-"+k]["warned_fraction"] for k in ("e20","c10","c8","c6","c4")]
        self.assertTrue(all(a<b for a,b in zip(warnings,warnings[1:])))

    def test_cpu_results(self):
        for dt in (.2,1.):
            r=read("cpu-"+str(dt)+".json")
            self.assertEqual(r["dt"],dt)
            self.assertEqual(r["seeds"],list(range(978001,978017)))
            self.assertEqual(set(r["layouts"]),set(route.LAYOUTS))
            traces=list(r["layouts"].values())
            traces.append(r["layouts"]["native16"]["zero_partner_inputs"])
            self.assertEqual(len(set(x["reference"] for x in traces)),1)
            for t in traces:
                self.assertEqual(t["fields"],455)
                self.assertTrue(t["exact"] and t["reference"]==t["actual"])
                self.assertIsNone(t["first"])

    def test_partition_reference(self):
        data=read("route-host.json")
        self.assertEqual(data["history"],route.MASK)
        rows=data["rows"]
        self.assertEqual(len({(r["n"],r["condition"])for r in rows}),12)
        for r in rows:
            self.assertEqual(r["slots"]*512,r["n"])
            self.assertEqual(r["high"],r["n"]//4)
            self.assertEqual(r["total"],r["n"]//32)
            self.assertEqual(r["after_mixed"],0)
            self.assertTrue(r["roundtrip"])
            if r["condition"]=="cluster":
                self.assertEqual(r["mixed"],0)
            elif r["condition"]=="stride":
                self.assertEqual(r["mixed"],r["total"])
