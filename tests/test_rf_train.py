"""RF single-learner source contract and offline audit. No CUDA or physics."""
import ast
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from robofidelity.rf_train import ARMS, ROOT, SOLVERS, learner_source, sha
from tools import rf_train_compare as report


def tree(rel):
    return ast.parse((ROOT / rel).read_text(encoding="utf8"))


def definition(parent, name):
    item, = [x for x in parent.body if getattr(x, "name", None) == name]
    return item


class TestFrozenSections(unittest.TestCase):
    def test_learner(self):
        old = definition(tree("scripts/p07/gait.py"), "train")
        new = definition(ast.parse(learner_source(False)), "run")
        def block(fn, prefix, end=""):
            indexed = [ast.unparse(x) for x in fn.body]
            first = next(i for i,x in enumerate(indexed) if x.startswith(prefix))
            last = next(i for i,x in enumerate(indexed) if x.startswith(end)) if end else len(indexed)
            return indexed[first:last]
        self.assertEqual(block(old, "use_bonus", "spec ="), block(new, "use_bonus", "start ="))
        self.assertEqual(block(old, "def observe"), block(new, "def observe"))
        self.assertNotIn("W61", learner_source(True))
        self.assertNotIn("qualification()", learner_source(True))
        self.assertIn("no exact simulator snapshot", learner_source(True))
        compile(learner_source(True), "<diagnostic>", "exec")
        self.assertEqual(learner_source(True).count("if update == 1: probe."), 4)

    def test_switches_are_distinct(self):
        self.assertEqual(SOLVERS["stock"], (False,False,False))
        self.assertEqual(SOLVERS["fixed"], (True,True,True))
        self.assertEqual(len(set(SOLVERS.values())), len(SOLVERS))
        for i,name in enumerate(("order","cone","grad")):
            self.assertEqual(SOLVERS[name], tuple(j == i for j in range(3)))

    def test_p08_reward_on_cpu(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional PyTorch CPU check")
        # Extract only the arithmetic, without importing simulation or queue modules.
        base = definition(tree("scripts/p07/objectives.py"), "Rewards")
        contrast = definition(definition(tree("scripts/p08/train.py"), "train"), "Contrast")
        bonus = definition(tree("scripts/p08/fast_vector.py"), "_bonus")
        ns = {"torch":torch}
        exec(compile(ast.Module([base,contrast,bonus], type_ignores=[]), "<frozen>", "exec"), ns)
        stopped = torch.tensor([True,False,True,False])
        terminal = torch.tensor([False,False,True,True])
        xy = torch.zeros((10,4,2))
        xy[-1,0,0] = 0.04
        swap = torch.tensor([0.,1.,0.,1.])
        for arm in ARMS:
            ns["arm"] = arm
            a,b = ns["Contrast"](4, "cpu"),ns["Rewards"](4, "cpu")
            for _ in range(11):
                aa = a.compute(stopped,xy,swap,terminal)
                bb = ns["_bonus"](b,arm,"band" if arm=="band" else "coupled",stopped,xy,swap,terminal)
                self.assertTrue(all(torch.equal(x,y) for x,y in zip(aa,bb)))


def trial(path, solver="stock", seed=8013):
    path.mkdir()
    protocol = dict(project="RoboFidelity", solver=solver, P08_treatment="coupled", updates=1,
                    worlds=512, first_update_probe=False)
    ident = dict(id=path.name, seed=seed, arm="coupled", actual_arm="coupled", protocol=protocol,
                 source_files=dict(adapter="a"*64, learner_sha256="b"*64),
                 **dict.fromkeys(report.INITIAL, "c"*64), **dict.fromkeys(report.RUNTIME, "test"))
    (path/"start.json").write_text(json.dumps(dict(ident, optimizer_start=0)))
    counts = dict.fromkeys(report.COUNTS, 0)
    row = dict(id=path.name, update=1, counts=counts, totals=counts, **report.clocks(1),
               checkpoint=dict(name="update-000001.pt",sha256="d"*64), **dict.fromkeys(report.METRICS, 0.))
    (path/"progress.jsonl").write_text(json.dumps(row)+"\n")
    result = dict(ident, **{k:v for k,v in row.items() if k!="id"}, status="trained",
                  training_complete=True, progress_sha256=sha(path/"progress.jsonl"), probe_sha256=None,
                  train_wall_s=1., actor_hash="e"*64,
                  construction_calls=dict(zip(("order","cone","grad"), map(int,SOLVERS[solver]))))
    (path/"result.json").write_text(json.dumps(result))
    return result


class TestReport(unittest.TestCase):
    def test_anonymous_pair_groups(self):
        with TemporaryDirectory() as temp, patch.object(report, "checkpoint",return_value=(0,"e"*64)), \
                patch.object(report, "stats",return_value={"changed":0}):
            root = Path(temp)
            trial(root/"private-A")
            trial(root/"private-B")
            trial(root/"private-C","fixed")
            trial(root/"private-D","order",8014)
            bad = root/"private-failure"
            bad.mkdir()
            (bad/"failure.txt").write_text("private diagnostic")
            r = report.report(root)
            self.assertEqual(len(r["trials"]),4)
            self.assertEqual(len(r["pairs"]),3)
            self.assertEqual(r["pairs"][0]["solvers"],["stock","stock"])
            self.assertEqual(r["pairs"][0]["different_updates"],0)
            self.assertEqual(r["failures"][0]["reason"],"failed")
            self.assertNotIn("private",json.dumps(r))

    def test_bad_result_and_clock(self):
        with TemporaryDirectory() as temp, patch.object(report, "checkpoint",return_value=(0,"e"*64)):
            root = Path(temp)
            path = root/"trial"
            item = trial(path)
            log = path/"progress.jsonl"
            log.write_text(log.read_text().replace('"physics_steps": 1638400','"physics_steps": 1'))
            self.assertEqual(report.report(root)["failures"][0]["reason"], "progress_digest")
            item["progress_sha256"] = sha(log)
            (path/"result.json").write_text(json.dumps(item))
            self.assertEqual(report.report(root)["failures"][0]["reason"], "progress_clock")

    def test_pair_mismatch(self):
        with TemporaryDirectory() as temp, patch.object(report, "checkpoint",return_value=(0,"e"*64)):
            path = Path(temp)/"trial"
            trial(path)
            a, b = report.read_run(path), report.read_run(path)
            b["meta"]["initial"]["initial_state_sha256"] = "1"*64
            p = report.compare(a,b)
            self.assertEqual(p["mismatched"], ["initial_state_sha256"])
            self.assertNotIn("actors",p)

    def test_numeric_zero_and_reversal(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("optional NumPy check")
        a = np.array([[0,1],[1,0]])
        b = np.array([[0,0],[1,1]])
        m = report.stats(a,b)
        self.assertEqual(m["first"], [0,1])
        self.assertEqual(m["changed"], 2)
        self.assertAlmostEqual(m["cosine"], .5)
        self.assertEqual(report.binary_stats(a,b), dict(n=4,left=2,right=2,lost=1,gained=1))
        self.assertIsNone(report.stats(a*0,b)["cosine"])
        self.assertIsNone(report.stats(a*0,b)["relative"])
        with self.assertRaises(report.Invalid):
            report.stats(a.astype(float),np.full((2,2), np.inf))

    def test_checkpoint_and_probe_roundtrip(self):
        try:
            import torch
            import numpy as np
        except ImportError:
            self.skipTest("optional CPU tensor readback")
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for index in (1,2):
                path = root / f"arbitrary-{index}"
                result = trial(path)
                start = json.loads((path/"start.json").read_bytes())
                row = json.loads((path/"progress.jsonl").read_bytes())
                arrays = {k:np.zeros(shape,dtype="f4") for k,shape in report.SHAPES.items()}
                arrays["ids"] = np.tile(np.arange(16384),4).reshape(32,2048)
                arrays.update({k:np.zeros(24,dtype="f4") for k in report.VECTORS})
                arrays["reward"][22,23] = index
                arrays["update"][0] = index
                np.savez(path/"first_update.npz", **arrays)
                result["probe_sha256"] = sha(path/"first_update.npz")
                result["protocol"]["first_update_probe"] = True
                start["protocol"] = result["protocol"]
                initial = hashlib.sha256(arrays["initial"].tobytes()).hexdigest()
                result["initial_sha256"] = start["initial_sha256"] = initial
                file = path/result["checkpoint"]["name"]
                actor = torch.from_numpy(arrays["update"])
                torch.save(dict(seed=result["seed"], update=1, source_files=result["source_files"],
                                protocol=result["protocol"], arm="keep_avg", treatment="coupled",
                                actor=dict(x=actor), optimizer={"state":{k:{"step":32} for k in range(17)}},
                                initial_sha256=initial, schedule_sha256=result["schedule_sha256"]),file)
                result["checkpoint"]["sha256"] = row["checkpoint"]["sha256"] = sha(file)
                result["actor_hash"] = hashlib.sha256(b"x"+actor.numpy().tobytes()).hexdigest()
                (path/"progress.jsonl").write_text(json.dumps(row))
                result["progress_sha256"] = sha(path/"progress.jsonl")
                (path/"result.json").write_text(json.dumps(result))
                (path/"start.json").write_text(json.dumps(start))
            r = report.report(root)
            self.assertEqual(r["failures"], [])
            pair, = r["pairs"]
            self.assertEqual(pair["actors"]["1"]["changed"], 1)
            self.assertEqual(pair["probe"]["arrays"]["reward"]["first"], [22,23])
            self.assertEqual(pair["probe"]["arrays"]["ids"]["changed"], 0)
            self.assertEqual(pair["probe"]["events"]["swap"]["gained"], 0)
            file.write_bytes(b"invalid checkpoint fixture")
            self.assertEqual(report.report(root)["failures"][0]["reason"], "checkpoint_digest")
