"""Audit archived 8015 action decoding by trial, lane and world."""
import contextlib
import copy
import io
import math
import unittest

from tools import rf_decode_eval as decode
from tools.rf_long_summary import IDENTITY, ROOT, load, verify_cases

BASE = ROOT/"data/rf_decode_eval"
FALL = ROOT/"data/rf_fall15"
PRIOR = ROOT/"data/rf_long_eval"


class TestDecodeEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = load(BASE/"summary.json")

    def test_clock_and_pairing(self):
        result = self.summary
        self.assertEqual((result["worlds"],result["steps"],result["training_updates"]), (3840,600,0))
        self.assertEqual((result["matrix"],result["solver"],result["panel"]), (decode.ev.MATRIX,"fixed","straight"))
        self.assertEqual(result["clock"],{"observations":600,"actions":600,"mirrors":600})
        self.assertEqual(result["front"],[2,5])
        self.assertEqual(set(result["cpu_gaussian_sha256"]),{str(x) for x in decode.SEEDS})
        self.assertEqual(len(set(result["cpu_gaussian_sha256"].values())),3)
        for train in ("stock","fixed"):
            sigma = result["sigma"][train]
            self.assertEqual(len(sigma),12)
            self.assertTrue(all(0<s and math.isfinite(s) for s in sigma))
        models = {x["train"]:x for x in load(PRIOR/"inputs.json")["models"] if x["seed"]==8015}
        self.assertEqual(len(result["arms"]),10)
        for lane,(train,seed,mask) in enumerate(decode.design()):
            name = decode.name_of(train,seed,mask)
            row = load(BASE/(name+".json"))
            self.assertEqual((row["lane"],row["noise_seed"],row["mask"]), (lane,seed,mask))
            for field in IDENTITY:
                self.assertEqual(row[field],models[train][field])
            self.assertEqual(decode.CHECKPOINTS[train],row["checkpoint"])

    def test_locked_scores_and_first_failures(self):
        with contextlib.redirect_stdout(io.StringIO()):
            decode.audit(BASE,FALL)
        for name in self.summary["arms"]:
            row = load(BASE/(name+".json"))
            verify_cases(row)
            self.assertEqual(len(row["first"]),384)
            self.assertEqual(len(row["reason"]),384)
            self.assertEqual(row["obs_verified"],sum(min(x+1,600) for x in row["first"]))
            for first,reason in zip(row["first"],row["reason"]):
                self.assertTrue(0<=first<=600 and 0<=reason<8)
                self.assertEqual(first==600,reason==0)
            for key,bit in (("fall",1),("joint_limit",2),("nonfinite",4)):
                self.assertEqual(row["all384"][key],sum(bool(v&bit) for v in row["reason"]))

    def test_reproducible_no_noise_controls(self):
        for train in ("stock","fixed"):
            reference = load(PRIOR/"solo15"/(train+"-8015.json"))
            score = load(BASE/(train+"-det.json"))
            for key in ("trace_sha256","cases","all384","strict","stops","actor","checkpoint"):
                self.assertEqual(score[key],reference[key])

    def test_reference_coverage_and_mismatch_detection(self):
        checks = decode.validate_reference(FALL,self.summary)
        self.assertTrue(checks["matches"])
        self.assertEqual(sum(len(x["conditions"]) for x in checks["references"].values()),11)
        self.assertEqual(set(checks["not_compared"]),
                         {"stock-all-23017","fixed-front-23017","fixed-other-23017"})
        changed = copy.deepcopy(self.summary)
        changed["arms"]["fixed-all-23018"]["first"][0] -= 1
        self.assertFalse(decode.validate_reference(FALL,changed)["matches"])

    def test_noise_does_not_advance_on_mirror(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional PyTorch CPU check")
        from unittest.mock import patch
        from types import SimpleNamespace
        import sys
        # Miniature two-world fixture. The actual 384-world results are
        # separately bound to the independent fall-only scripts above.
        unit = torch.arange(3*2*12,dtype=torch.float32).reshape(3,2,12)
        std = torch.arange(1,13,dtype=torch.float32)
        deltas = {k:decode.perturbation(unit,std,k) for k in ("all","front","other")}
        self.assertTrue(torch.equal(deltas["front"]+deltas["other"], deltas["all"]))
        self.assertTrue(torch.equal(deltas["front"][:,:,2],unit[:,:,2]*std[2]))
        self.assertTrue(torch.equal(deltas["front"][:,:,5],unit[:,:,5]*std[5]))
        self.assertEqual(torch.count_nonzero(deltas["front"]).item(),12)
        trials = [({"case":key},None) for key in ("det","all","front","other")]
        ix,sign = torch.arange(11,-1,-1),-torch.ones(12)
        fake = SimpleNamespace(mirror_indices=lambda device:(ix,sign))
        def make_runner(legacy,matrix,observe):
            def panel(sim,predict,*args):
                for t in range(3):
                    observe()
                    x = torch.zeros(8,12)
                    action = predict(x)
                    mirror = predict(x)
                    self.assertTrue(torch.equal(action[2:4],deltas["all"][t]))
                    self.assertTrue(torch.equal(mirror[2:4],deltas["all"][t][:,ix]*sign))
                    self.assertTrue(torch.equal(action[:2],x[:2]))
            return panel
        with patch.object(decode.ev,"T",3),patch.object(decode.ev,"N",2), \
                patch.dict(sys.modules,{"p03.cmd_common":fake}),patch.object(decode.ev,"runner",make_runner):
            with decode.decoding(trials,deltas) as clock:
                decode.ev.runner(None,None,lambda:None)(None,lambda x:x)
            self.assertEqual(clock,{"observations":3,"actions":3,"mirrors":3})

    def test_front_diagnostic_reconstruction(self):
        ref = load(FALL/"front23017.json")
        self.assertEqual(ref["seed"],23017)
        self.assertEqual(ref["input"],next(x for x in self.summary["weights"] if x["train"]=="fixed"))
        self.assertEqual(ref["matrix"],self.summary["command_digest"])
        self.assertEqual(ref["script"],decode.sha(ROOT/"tools/rf_front15.py"))
        for arm,case in (("mean","fixed-det"),("all","fixed-all-23017"),
                         ("front","fixed-front-23017"),("others","fixed-other-23017")):
            for field in ("first","reason"):
                self.assertEqual(ref["arms"][arm][field],self.summary["arms"][case][field])

    def test_separate_falls_from_stopping(self):
        arms = self.summary["arms"]
        for name in ("fixed-front-23017",*(f"{train}-all-{seed}" for seed in decode.SEEDS
                                           for train in ("stock","fixed"))):
            x = load(BASE/(name+".json"))["cases"]
            self.assertEqual(x["dense_settled"],x["exchange_joint"])
            self.assertTrue(all(x["speed"][i] and x["post_switch_count"][i]>0
                                for i,full in enumerate(x["full"]) if full))
        for k,expected in (("fixed-front-23017",(5,221)),("fixed-other-23017",(381,0)),
                           ("fixed-det",(384,0)),("stock-det",(86,185))):
            self.assertEqual((arms[k]["all384"]["fall"],arms[k]["strict"]),expected)
