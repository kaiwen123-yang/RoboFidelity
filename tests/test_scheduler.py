"""CPU reference tests. Run via python -B -m unittest discover -s tests."""
import itertools
import json
import math
import unittest

from robofidelity.scheduler import Batch, PolicyBudget, RetryFine, Scheduler, demo


A = PolicyBudget("A", "go2", 3, 1)
B = PolicyBudget("B", "go2", 2, 1)
C = PolicyBudget("C", "arm", 2, 1)
RA = [("A", 2, .3), ("A", 0, .2), ("A", 1, .3)]
RB = [("B", 1, .9), ("B", 0, .3)]
RC = [("C", 0, .7), ("C", 1, .4)]


def identity(batch):
    # Deliberately return completions in reverse order.
    return [(key, (batch.model_id, key)) for key in reversed(batch.keys)]


def fine_ids(plan, policy):
    return sorted(w for b in plan if b.precision == "fine" for p, w in b.keys if p == policy)


class QuotaTest(unittest.TestCase):
    def test_global_ranking_counterexample(self):
        proof = demo()
        self.assertEqual(proof["global_A"], [[0], []])
        self.assertEqual(proof["per_policy_A"], [[0], [0]])
        self.assertEqual(proof["completed_updates"], 2)

    def test_exhaustive_slot_permutations_and_model_separation(self):
        expected = (
            Batch("arm", "coarse", (("C", 1),)),
            Batch("arm", "fine", (("C", 0),)),
            Batch("go2", "coarse", (("A", 0), ("A", 2), ("B", 0))),
            Batch("go2", "fine", (("A", 1), ("B", 1))),
        )
        s = Scheduler([B, C, A])
        for rows in itertools.permutations(RA + RB + RC):
            self.assertEqual(s.plan(rows), expected)
        self.assertEqual(s.actions_in_update, 0)
        self.assertEqual(Scheduler([C, A, B]).plan(RA + RC + RB), expected)

    def test_partner_and_batch_width_cannot_steal_quota(self):
        solo = Scheduler([A]).step(RA, identity)["A"]
        for partner, other in [(B, RB), (B, [("B", 0, 30.), ("B", 1, 40.)]), (C, RC)]:
            for limit in (1, 2, 3, 512, None):
                s = Scheduler([partner, A])
                out = s.step(other + RA, identity, max_batch_size=limit)
                self.assertEqual(out["A"], solo)
                self.assertEqual([v.value[1] for v in out["A"]], [("A", i) for i in range(3)])
                self.assertEqual([v.used for v in out["A"]], ["coarse", "fine", "coarse"])

    def test_top_k_is_exact_for_ties_and_one_ulp(self):
        s = Scheduler([A])
        self.assertEqual(fine_ids(s.plan(RA), "A"), [1])
        self.assertEqual(fine_ids(s.plan([("A", 2, -0.), ("A", 1, 0.), ("A", 0, -0.)]), "A"), [0])
        higher = math.nextafter(.3, math.inf)
        self.assertEqual(fine_ids(s.plan([("A", 2, higher)] + RA[1:]), "A"), [2])

    def test_zero_full_and_partial_tail(self):
        for k in (0, 3):
            s = Scheduler([PolicyBudget("A", "go2", 3, k)])
            batches = s.plan(RA, max_batch_size=2)
            self.assertEqual([len(b.keys) for b in batches], [2, 1])
            self.assertEqual(len(fine_ids(batches, "A")), k)

    def test_validation_precedes_dispatch(self):
        for x in (math.nan, math.inf, -math.inf, "3", None, False, 10**400):
            with self.assertRaises(ValueError):
                Scheduler([A]).step([("A", 2, x)] + RA[1:], lambda b: self.fail(str(b)))
        for rows in (RA[:-1], RA + [RA[0]], RA + RB,
                     [("A", 3, .1)] + RA[1:], [("A", True, .1)] + RA[1:],
                     [("A", -1, .1)] + RA[1:]):
            with self.assertRaises(ValueError):
                Scheduler([A]).plan(rows)
        with self.assertRaises(ValueError):
            Scheduler([A, A])
        for args in [("A", "go2", 2, 3), ("", "go2", 3, 1), ("A", " ", 3, 1),
                     ("A", "go2", 3, -1), ("A", "go2", 0, 0), ("A", "go2", 1, True)]:
            with self.assertRaises(ValueError):
                PolicyBudget(*args)
        with self.assertRaises(ValueError):
            Scheduler([A]).plan(RA, max_batch_size=0)


class ExecutionTest(unittest.TestCase):
    def test_retry_failed_world_only_never_charges_a_partner(self):
        calls = []

        def evaluate(batch):
            for key in batch.keys:
                calls.append((key, batch.precision))
                if key == ("A", 2) and batch.precision == "coarse":
                    yield key, RetryFine("iteration limit")
                else:
                    yield key, (batch.model_id, key)

        s = Scheduler([A, B])
        result = s.step(RA + RB, evaluate, max_batch_size=2)
        self.assertEqual(result["B"], Scheduler([B]).step(RB, identity)["B"])
        self.assertEqual(result["A"][2].fallback_reason, "iteration limit")
        self.assertEqual((result["A"][2].planned, result["A"][2].used), ("coarse", "fine"))
        self.assertEqual(sum(v.planned == "fine" for v in result["A"]), 1)
        self.assertEqual(sum(v.used == "fine" for v in result["A"]), 2)
        self.assertEqual(len(calls), 6)
        self.assertEqual(calls[-1], (("A", 2), "fine"))

    def test_failure_cannot_advance_the_clock(self):
        s = Scheduler([A])
        for bad in (lambda b: [], lambda b: identity(b) * 2, lambda b: [(("B", 1), 0.)],
                    lambda b: [(("A", False), 0.), (("A", 2), 0.)]):
            with self.assertRaises(ValueError):
                s.step(RA, bad)
        with self.assertRaises(RuntimeError):
            s.step(RA, lambda b: [(k, RetryFine("invalid state")) for k in b.keys])
        self.assertEqual(s.actions_in_update, 0)
        s.step(RA, identity)
        self.assertEqual(s.actions_in_update, 1)

    def test_checkpoint_only_after_complete_update(self):
        s = Scheduler([A], actions_per_update=2)

        def during_dispatch(batch):
            with self.assertRaises(RuntimeError):
                s.checkpoints()
            return identity(batch)

        with self.assertRaises(RuntimeError):
            s.commit_update()
        s.step(RA, during_dispatch)
        with self.assertRaises(RuntimeError):
            s.commit_update()
        with self.assertRaises(RuntimeError):
            s.checkpoints()
        s.step(RA, identity)
        with self.assertRaises(RuntimeError):
            s.checkpoints()
        with self.assertRaises(RuntimeError):
            s.step(RA, identity)
        s.commit_update()
        self.assertEqual(Scheduler.resume(s.checkpoints().values()).completed_updates, 1)

    def test_regroup_on_boundary_and_reject_mixed_clocks(self):
        s = Scheduler([A, B], actions_per_update=1)
        t = Scheduler([C], actions_per_update=1)
        s.step(RA + RB, identity)
        s.commit_update()
        a = s.checkpoints()["A"]
        with self.assertRaises(ValueError):
            Scheduler.resume([a, t.checkpoints()["C"]])
        t.step(RC, identity)
        t.commit_update()
        packed = Scheduler.resume([t.checkpoints()["C"], a])
        self.assertEqual(packed.checkpoints()["A"], a)
        self.assertEqual(packed.step(RC + RA, identity, max_batch_size=1)["A"],
                         s.step(RA + RB, identity)["A"])
        packed.commit_update()
        self.assertEqual(packed.completed_updates, 2)
        with self.assertRaises(ValueError):
            Scheduler.resume([a, a])
        for field, corrupt in [("schema", "unknown"), ("rule", "random"),
                               ("actions_per_update", False), ("completed_updates", -1)]:
            row = json.loads(a)
            row[field] = corrupt
            with self.assertRaises(ValueError):
                Scheduler.resume([json.dumps(row)])


if __name__ == "__main__":
    unittest.main()
