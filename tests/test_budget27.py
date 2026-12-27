import itertools
import statistics
from importlib.util import find_spec
from unittest import TestCase, skipUnless

from robofidelity import budget27 as b
from tools import rf_budget27 as run, rf_batch26 as batch


class Demand(TestCase):
    def test_dual_certificate_and_actual_budget(self):
        # Enumerate every joint assignment, including a nonmonotone measured cost.
        z = [[.65,.82,.9],[.24,.42,.82],[.2,.22,.23],[.1,.2,.3]]
        for cost in ([1,1.3,2], [1.1,1,.9], [1,1,1], [.4,1.1,1.5], [1.3,.7,1.1]):
            result = b.fit_price(z, cost)
            choices = [b.maximize(x, cost, result["price"]) for x in z]
            self.assertLessEqual(result["time"], cost[1]+1.e-12)
            actual = statistics.mean(v[j] for v,j in zip(z, choices, strict=True))
            self.assertAlmostEqual(actual, result["benefit"])
            feasible = []
            for k in itertools.product(range(3), repeat=len(z)):
                if statistics.mean(cost[i] for i in k) <= cost[1]:
                    feasible.append(statistics.mean(row[i] for i,row in zip(k,z,strict=True)))
            self.assertLessEqual(max(feasible), result["dual"]+1.e-10)
            self.assertLessEqual(actual, max(feasible)+1.e-10)
        with self.assertRaises(ValueError):
            b.fit_price(z, [0., 1., 1.2])

    def test_dag_and_work(self):
        records = {str(s): {"ck": {str(a): str(s) for a in b.AGES}} for s in run.history.TRAIN}
        d = run.design(records)
        self.assertEqual(len(d), 27)
        seen = set()
        for k,j in d.items():
            self.assertTrue(set(j.get("needs", [])+j.get("after", [])) <= seen)
            seen.add(k)
            if not j.get("cpu"):
                self.assertTrue(batch.task(k,j)["alone"])
            if j["kind"] == "price":
                self.assertTrue(set(j["seeds"]).isdisjoint(run.relay.IDS))
        for label in ("direct", "dynamic", "waves"):
            for count in (4,12,512):
                q = run.schedule(run.relay.IDS, label, count)
                self.assertEqual(sum(len(x)*n for x,n in q), 24*count)
                for seed in run.relay.IDS:
                    self.assertEqual(sum(x.count(seed)*n for x,n in q), count)
        self.assertEqual([b.age_key(u) for u in (0,160,161,352,353,511)], [64,64,256,256,448,448])

    @skipUnless(find_spec("torch"), "D54 CPU")
    def test_same_world_ranking_when_slots_change(self):
        import torch as t
        t.set_num_threads(1)
        g = t.Generator().manual_seed(27)
        x = t.randn((5,512), dtype=t.double, generator=g)
        x[0].zero_()
        costs = t.tensor([[1., 1.2, 1.7]], dtype=t.double).repeat(5,1)
        rates = t.tensor([[5.],[.0],[.23],[1.],[.27]], dtype=t.double)
        selected, q, values = b.allocate(x, costs, rates, "priced")
        self.assertTrue(t.equal(selected.sum(1), q))
        self.assertEqual(q[0].item(), 64)
        self.assertEqual(q[1].item(), 256)
        self.assertTrue(selected[0,:64].all())
        for i in range(len(q)):
            k = b.maximize(values[i].tolist(), costs[i].tolist(), float(rates[i,0]))
            self.assertEqual(int(q[i]), b.OPTIONS[k])
            same = b.allocate(x[i:i+1], costs[i:i+1], rates[i:i+1], "priced")[0]
            self.assertTrue(t.equal(selected[i], same[0]))
        reverse = b.allocate(x.flip(0), costs.flip(0), rates.flip(0), "priced")
        self.assertTrue(t.equal(reverse[0].flip(0),selected))
        for method in ("event", "random"):
            take, fresh, _ = b.allocate(x, costs, rates, method, -x)
            self.assertTrue(t.equal(fresh, q) and t.equal(take.sum(1), q))
        subs = t.where(selected,10,2).to(t.int32)
        layout = b.private_order(subs.flatten())
        self.assertEqual(sorted(layout.tolist()), list(range(5*512)))
        warp = set(map(int,layout[:5*128]))
        for i in range(5):
            separate = b.private_order(subs[i])
            self.assertEqual({v%512 for v in warp if v//512 == i}, set(map(int,separate[:128])))
