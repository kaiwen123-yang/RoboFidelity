"""Keep development measurements separate from B3. No server or GPU required."""
import collections
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import rf_batch26 as batch, rf_verify26 as verify, rf_reconcile26 as audit

ROOT=Path(__file__).resolve().parents[1]


class Verify(unittest.TestCase):
    def test_previous(self):
        d=audit.read(ROOT/"data/review26/long.json")
        self.assertEqual(d["plans"],dict(go2=audit.GPU,cpu=audit.CPU,scale=audit.SCALE))
        for block in (1,2):
            for arm in ("tile02","tile10","tile20","v24"):
                r=d["layouts"][f"b{block}-{arm}"]
                self.assertEqual((r["matches"],r["raw_agreement"]),(24,192))
                self.assertTrue(r["verified"])
            for arm in ("native02","native10","native20"):
                r=d["layouts"][f"b{block}-{arm}"]
                self.assertFalse(r["verified"])
                self.assertIsNone(r["time_ratio"])
        for arm,k in zip(("v8","v24","ref02","tile02","tile10","tile20"),(13,13,14,14,6,7)):
            self.assertEqual(d["totals"][arm]["qualified"],k)
        self.assertEqual(len(d["scalar_ms_warp_ms_ratio"]),36)
        for b in (1,2):
            for n in (4096,8192,12288,16384,24576,32768):
                for w in (1,2,4):
                    a,z,r=d["scalar_ms_warp_ms_ratio"][f"w{b}-{n}-{w}"]["late10_2"]
                    self.assertAlmostEqual(a/z,r)
                    self.assertEqual(r>1,n<=8192)

    def test_counter(self):
        x=dict(panels=dict(now=256,lag30=280,straight=280),strict=816,fall=11,
               joint_limit=0,nonfinite=0,qualified=True)
        y=dict(x,fall=12,qualified=False)
        self.assertTrue(audit.score(x))
        self.assertFalse(audit.score(y))
        with self.assertRaises(ValueError):
            audit.score(dict(x,qualified=False))
        rows={u:{2:x if u in (64,192,256,320) else y} for u in audit.STEPS}
        z=audit.timeline(rows,{(u,2):u+1 for u in rows})
        self.assertEqual(z["confirmations"],{2:(256,257)})
        self.assertEqual(z["retained"],0)

    def test_dependencies(self):
        with patch.object(verify,"sha",return_value="pin"):
            jobs=verify.jobs(ROOT)
        self.assertEqual(collections.Counter(j["kind"] for j in jobs.values()),
                         dict(control=48,console=10,judge=6))
        p=batch.design(ROOT,jobs,"rf_verify26",{},{}, "a"*40,12,("scale23",audit.SCALE))
        self.assertIsNone(p["deadline"])
        self.assertTrue(all(t["alone"] == (t["lane"]=="gpu") and t["tries"]==1 for t in p["tasks"]))
        self.assertEqual(p["gpu_after"],["../scale23/lanes-complete.json#plan","==",audit.SCALE])
        for stage in ("judge","console"):
            seq=[[j.get("width",j.get("cap")) for j in jobs.values()
                  if j["kind"]==stage and j["block"]==b] for b in (1,2)]
            self.assertEqual(seq[0],seq[1][::-1])

    def test_panels(self):
        ids=list(range(24))
        for w in (8,16,24):
            self.assertEqual(sum(verify.batches(ids,w),[]),ids)
        with self.assertRaises(ValueError):
            verify.batches([0]*24,8)
