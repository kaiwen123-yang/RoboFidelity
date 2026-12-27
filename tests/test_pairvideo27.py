from pathlib import Path
import unittest
from tools import rf_pairvideo27 as video


class Pairs(unittest.TestCase):
    def test_external_decisions(self):
        meta = video.read(Path(video.ROOT)/"data/review27/video.json")
        self.assertTrue(meta["full_readback"])
        self.assertEqual(meta["plan"],video.PLAN)
        self.assertEqual(meta["verified_cases"], 2*3*2*32)
        self.assertEqual(meta["stream"]["nb_read_frames"], "300")
        for (b,s,p,i,u,_), rec in zip(video.CASES,meta["pairs"],strict=True):
            self.assertEqual((s,p+1,i), (rec["seed"],rec["panel"],rec["case_index"]))
            self.assertEqual([v["update"] for v in rec["pair"]],[u,512])
            for row in rec["pair"]:
                z = row["case"]
                self.assertEqual(z["qualified"], not z["drop"] and not z["limited"] and
                                 z["hold"]>=10 and z["tip_changes"]>=2 and z["support_yaw"] >= video.math.pi)
        self.assertEqual([x["all_success"] for x in meta["pairs"][0]["pair"]], [57,57])
        self.assertEqual([x["snapshot_pass"] for x in meta["pairs"][0]["pair"]], [False,True])
