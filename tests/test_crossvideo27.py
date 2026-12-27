"""Video times, immutable panel identity and terminal checks for body drift and pad contacts."""
import importlib.util
import unittest

from tools import rf_crossvideo27 as v


class Replay(unittest.TestCase):
    def test_recorded_cases(self):
        meta = v.read(v.ROOT/"data/review27/cross-video.json")
        report = v.read(v.ROOT/"data/review27/cross-training.json")
        self.assertTrue(meta["full_readback"])
        self.assertEqual(meta["plan"], report["inputs"]["plan"])
        self.assertEqual(meta["plan"],v.PLAN)
        self.assertEqual(meta["verified_cases"],384)
        self.assertEqual(meta["stream"]["codec_type"],"video")
        self.assertEqual(meta["stream"]["r_frame_rate"],"25/1")
        self.assertEqual(meta["stream"]["nb_read_frames"],"510")
        self.assertEqual((meta["fps"],meta["action_ms"],meta["native_ms"]),(25,20,1))
        self.assertEqual(sum(v.LENGTH[r]+v.FREEZE for r,_,_,_ in v.CASES),510)
        for key in ("poses","sha256"):
            self.assertRegex(meta[key],"^[0-9a-f]{64}$")
        for g, (name,s,j,passed) in zip(meta["pairs"],v.CASES,strict=True):
            self.assertEqual((g["robot"],g["panel"],g["index"],g["seed"]),(name,s,j,v.SEED))
            self.assertEqual([a["passed"] for a in g["pair"]],[passed,not passed])
            self.assertTrue(all((p["hold"]>=10)==p["passed"] for p in g["pair"]))
        self.assertEqual(meta["pairs"][0]["pair"][1]["first_failure"],116)
        self.assertEqual(meta["pairs"][1]["pair"][0]["first_failure"],99)
        self.assertEqual([x["both"] for p in meta["pairs"][2:] for x in p["pair"]],[0,77,77,0])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy replay")
    def test_fall_cannot_be_undone_by_recovery(self):
        import numpy as np
        h=v.LENGTH["g1"]
        q=np.zeros((h,36))
        q[:,2]=.8
        q[45,0]=.61
        case=dict(failed_at=[45],result=dict(hold=[0],min_height=[float(np.float32(.8))]))
        evidence,history=v.summary("g1",dict(q=q,v=np.zeros((h,35))),case,0,None)
        self.assertFalse(evidence["passed"])
        self.assertEqual(history[44],45)
        self.assertEqual(max(history[45:]),0)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy replay")
    def test_grasp_requires_both_pads(self):
        import numpy as np
        h=v.LENGTH["panda"]
        q=np.zeros((h,16))
        q[:,11]=.15
        q[:,7:9]=.02
        data=dict(q=q,v=np.zeros((h,15)),pads=np.ones((h,2),bool))
        data["pads"][-10,0]=False
        case=dict(failed_at=[-1], result=dict(hold=[9],two_pads=[h-1],min_height=[float(np.float32(.15))]))
        self.assertFalse(v.summary("panda",data,case,0,np.zeros(16))[0]["passed"])
        case["result"]["hold"][0]=10
        with self.assertRaisesRegex(ValueError,"case judgment"):
            v.summary("panda",data,case,0,np.zeros(16))
