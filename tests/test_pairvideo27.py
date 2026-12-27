from pathlib import Path
import unittest
from tools import rf_pairvideo27 as video,rf_handshift27 as shifts


class Pairs(unittest.TestCase):
    def test_matched_evidence_preselection(self):
        stamps=video.ROOT/"data/review27"
        self.assertEqual(video.read(stamps/"palm27.json")["plan"],video.SECOND)
        self.assertEqual(len(video.PAIRED_TITLES),len(video.CASES))
        for block,s,p,i,u,title in video.CASES:
            left,right=video.inputs_at("old","new",u)
            self.assertEqual((left[3:],right[3:]),((5,512),(2,512)))
            self.assertEqual([r[-1] for r in video.inputs_at("old",None,u)],[u,512])
            actor=video.read(stamps/"palm27.json")["jobs"][f"train-{block}-shared"]
            self.assertIn(s,actor["seeds"])
            self.assertEqual(len(actor["panels"]),2)

    def test_criterion_precedence(self):
        good=dict(drop=False,limited=False,support_yaw=video.math.pi,tip_changes=2,hold=10,qualified=True)
        self.assertEqual(shifts.failure(good),5)
        for expected,change in enumerate([{"drop":True,"hold":0},{"limited":True},{"support_yaw":1.},
                                           {"tip_changes":1},{"hold":9}]):
            self.assertEqual(shifts.failure(dict(good,qualified=False,**change)),expected)
        with self.assertRaisesRegex(ValueError,"case label"):
            shifts.failure(dict(good,drop=True))

    def test_published_step_clocks_and_cases(self):
        base=video.ROOT/"data/review27"
        proofs=video.read(base/"hand-step-video.json")
        old=video.read(base/"video.json")["pairs"]
        full=video.read(base/"hand-cases.json")["times"]["512"]["examples"]
        self.assertTrue(proofs["full_readback"])
        self.assertEqual(proofs["plan"],[video.PLAN,video.SECOND])
        self.assertEqual(proofs["train_ms"],[5,2])
        self.assertEqual(proofs["stream"]["nb_read_frames"],"300")
        self.assertEqual(proofs["verified_cases"],384)
        for i,(x,y) in enumerate(zip(old,proofs["pairs"],strict=True)):
            self.assertEqual(y["title"],video.PAIRED_TITLES[i])
            for k in ("seed","panel","case_index","scenario"):
                self.assertEqual(x[k],y[k])
            self.assertEqual([v["case"] for v in y["pair"]],full[str(x["seed"])]["pair"])
            self.assertEqual([v["update"] for v in y["pair"]],[512,512])
            self.assertEqual(x["pair"][1]["actor"],y["pair"][0]["actor"])
        self.assertEqual([p["case"]["qualified"] for p in proofs["pairs"][2]["pair"]],[False,True])
        self.assertEqual([p["snapshot_pass"] for p in proofs["pairs"][2]["pair"]],[True,False])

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
