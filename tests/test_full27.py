import tempfile
from pathlib import Path
import unittest

from tools import rf_full27 as full, rf_batch26 as batch
from tools.rf_pool import write


class Delivery(unittest.TestCase):
    def test_before_the_first_epoch(self):
        seen = set()
        d = full.design()
        self.assertEqual(len(d), 24)
        for name, j in d.items():
            self.assertTrue(set(j.get("needs", [])+j.get("after", [])) <= seen)
            seen.add(name)
            if j["kind"] == "train":
                self.assertEqual(j["seeds"], list(range(2319025,2319049)))
                self.assertEqual(j["updates"]*j["worlds"]*24*32, 201326592)
                self.assertEqual(j["steps"], list(range(64,513,64)))
            if j["kind"] == "judge":
                self.assertEqual(j["python"], "py40")
                self.assertTrue(batch.task(name, j)["alone"])
                self.assertEqual(j["needs"], [j["source"]])
        self.assertEqual(d["periodic"]["after"], ["priced-report"])
        info = dict(admission=False, tested=dict(stock=dict(eligible=True, inside_pair_s=[1., 1.]),
                                                  periodic=dict(eligible=True, inside_pair_s=[.94,.95])))
        self.assertFalse(full.ready(info, "priced"))
        self.assertTrue(full.ready(info, "periodic"))
        info["tested"]["periodic"]["inside_pair_s"][0] = .97
        self.assertFalse(full.ready(info, "periodic"))

    def test_real_returns_count_once_even_when_final_failed(self):
        d = full.design()
        with tempfile.TemporaryDirectory() as td:
            top = Path(td)
            def put(key, obj):
                write(top/"receipts"/(key+".json"), obj)
            put("priced", dict(exact_prefix=True, train_s=90, calibration={}, pilot_first=[None,None],
                               high=1, work=100, replays=2, route="strict-small"))
            for hits in (5, 6):
                for i, u in enumerate(full.STEPS):
                    key = f"priced-u{u}"
                    rows = []
                    for s in full.ROSTER:
                        good = s < full.ROSTER[0]+hits and i in (4,5,6)
                        rows.append(dict(seed=s, strict=840 if good else 600, fall=0, joint_limit=0, nonfinite=0,
                                         panels={p:280 if good else 200 for p in ("now","lag30","straight")},
                                         qualified=good))
                    put(key, dict(job=d[key], rows=rows, clock={s:100+i for s in full.ROSTER},
                                  judge_s=1., returned=800+i))
                report = full.report(top,d["priced-report"])
                self.assertEqual((report["n"],report["retained"],report["wall_s"]), (hits,0,107))
                self.assertEqual(report["t6"], 105 if hits >= 6 else None)
