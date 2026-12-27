from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools import rf_resume27 as repair, rf_batch26 as batch, rf_relay26 as relay
from tools.rf_pool import write, sha, read


class Repair(unittest.TestCase):
    def test_regression_both_timers_survive_real_comparison(self):
        with TemporaryDirectory() as d:
            directory = Path(d)
            f, g = directory/"waves", directory/"dynamic"
            def record(dest, x, duration):
                write(dest/"trace.json", {"trajectory": {"u": [dict(weights=x)]}})
                return dict(decisions=123, inside_s=duration, trace=sha(dest/"trace.json"),
                            outputs=dict(u=dict(checkpoint=dict(actor=x, identity="state"))))
            for candidate in ("a", "b"):
                row = relay.compare_runs(f, record(f, "a", 7), g, record(g, candidate, 5))
                data = batch.receipt("key", "fingerprint", {}, 100, 120, 20, row)
                write(directory/"receipt.json", data)
                data = read(directory/"receipt.json")
                self.assertEqual(data["seconds"], 20)
                self.assertEqual(data["inside_pair_s"], [7, 5])
                self.assertEqual(data["eligible"], candidate == "a")
                if candidate != "a":
                    self.assertEqual(data["first"]["field"], "weights")
                    self.assertEqual(data["actor_changed"], ["u"])
            with self.assertRaisesRegex(ValueError, "reserved"):
                batch.receipt("key", "hash", {}, 0, 1, 1, dict(eligible=True, seconds=[1, 2]))
            with self.assertRaisesRegex(ValueError, "identity coverage"):
                relay.mismatch({"u": [{}]}, {})

    def test_only_missing_work(self):
        original = relay.design()
        states = dict.fromkeys(original, "done")
        states.update(dict.fromkeys(repair.RECHECK, "failed"))
        for key, job in original.items():
            if any(states[n] != "done" for n in job.get("needs", [])):
                states[key] = "blocked"
        plan = repair.scope(original, states)
        self.assertEqual(Counter(j["kind"] for j in plan.values()),
                         dict(reuse=5, recheck=6, train=14, judge=8, compare=7))
        seen = set()
        for name, task in plan.items():
            self.assertTrue(set(task.get("needs", [])) <= seen)
            seen.add(name)
            if not task.get("cpu"):
                self.assertEqual(states[name], "blocked")
                self.assertEqual(task, original[name])
                self.assertTrue(batch.task(name, task)["alone"])
        self.assertNotIn("d1-periodic", plan)
        self.assertNotIn("d1-random", plan)
        states["d1-mj10"] = "done"
        with self.assertRaisesRegex(ValueError, "scope changed"):
            repair.scope(original, states)

    def test_replay_rejects_drift(self):
        with TemporaryDirectory() as d:
            root = Path(d).resolve()
            p = root/"file"
            p.write_bytes(b"left")
            data = dict(file=dict(bytes=4, sha256=sha(p)))
            self.assertEqual(p, repair.original_file(root, data, "file"))
            p.write_bytes(b"lost")
            with self.assertRaisesRegex(ValueError, "changed released input"):
                repair.original_file(root, data, "file")
