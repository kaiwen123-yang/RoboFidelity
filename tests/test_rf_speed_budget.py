"""Independent receipt checks, plus optional NumPy tests for the variable Go2 allocator."""
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/speed20/budget"
HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
if HAVE_NUMPY:
    import numpy as np
    from tools import rf_speed_budget as b


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Receipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = read(DATA / "report.json")
        cls.head = read(DATA / "heads.json")
        cls.trace = read(DATA / "schedule.json")

    def test_source_disjointness(self):
        self.assertEqual(self.head["seeds"], list(range(941001, 941009)))
        self.assertEqual(self.report["seeds"], list(range(941009, 941017)))
        self.assertEqual(self.report["program"], sha(ROOT / "tools/rf_speed_budget.py"))
        self.assertEqual(self.head["program"], self.report["program"])
        self.assertEqual(self.report["schedule"], sha(DATA / "schedule.json"))
        self.assertEqual(self.report["heads"], sha(DATA / "heads.json"))
        self.assertEqual(self.trace["heads"], self.report["heads"])
        prior = read(ROOT / "data/longitudinal20/panel.json")["sources"]
        scores = read(ROOT / "data/balance20/screening.json")["binding"]
        for block, doc in (("c01", self.head), ("c02", self.report)):
            sources = doc["sources"]
            self.assertEqual(sources["design"], sha(ROOT / "data/behavior/design.json"))
            self.assertEqual({k for k in sources if k.startswith("c") and "-probe" not in k},
                             {k for k in scores if k.startswith("c01-")})
            if block == "c01":
                self.assertFalse(any(k.startswith("c02") for k in sources))
            for wave, inputs in prior.items():
                if wave.startswith("c01"):
                    self.assertEqual(sources[wave], scores[wave])
                if wave.startswith(block):
                    for update in ("128", "384"):
                        self.assertEqual(sources[f"{wave}-probe{update}"]["archive"], inputs[update])
        self.assertEqual(len(prior), 26)

    def test_oof_choice_and_holdout(self):
        for name, head in self.head["heads"].items():
            r = self.report["results"][name]
            for kind, series in head["oof"].items():
                self.assertEqual(len(series["curve"]), 65)
                for target, test in zip(series["targets"], r["frontier"][kind]["tests"], strict=True):
                    feasible = [(p, j) for j, (p, y) in enumerate(series["curve"]) if y <= target["cap"] + 1e-12]
                    idx = min(feasible)[1]
                    self.assertEqual(target["index"], idx)
                    self.assertEqual(test["index"], idx)
                    rate, loss = r["frontier"][kind]["curve"][idx]
                    self.assertAlmostEqual(rate, test["rate"])
                    self.assertAlmostEqual(loss, test["gap"] + test["limit"])
                    for i in (0, 1):
                        self.assertAlmostEqual(sum(x[i] for x in target["by_seed"]) / 8, series["curve"][idx][i])
            self.assertEqual(head["selected"], head["oof"]["learn"]["targets"][2]["index"])
            a = r["summary"]
            d = a["dynamic"]
            self.assertLessEqual(a["oracle_any"]["path"], a["oracle_same"]["path"])
            self.assertLessEqual(a["oracle_same"]["path"], d["path"])
            self.assertAlmostEqual(a["low"]["path"] - d["saved"] + d["harm"], d["path"])
            self.assertAlmostEqual(.75 * a["low"]["path"] + .25 * a["high"]["path"], a["uniform25"]["path"])
            for method, value in a.items():
                if method.startswith("same_"):
                    self.assertAlmostEqual(value["fraction"], d["fraction"])
            for j, seed in enumerate(self.report["seeds"]):
                policies = [p for p in r["policies"] if p["seed"] == seed]
                self.assertEqual(len(policies), 13)
                self.assertAlmostEqual(sum(p["path"] - p["uniform25"] for p in policies) / 13, d["seed_gap"][j])
                self.assertAlmostEqual(sum(p["fraction"] for p in policies) / 13, d["seed_fraction"][j])

    def test_workload(self):
        traces = self.trace["schedules"]
        self.assertEqual(len(traces), 1248)
        self.assertEqual(self.trace["indices"], list(range(0, 160, 8)))
        for key, details in self.report["results"].items():
            for method in ("dynamic", "dynamic25", "pooled25"):
                rows = [x for x in traces if x["family"] + str(x["update"]) == key and x["method"] == method]
                self.assertEqual(len({x["policy_id"] for x in rows}), 104)
                self.assertEqual(rows[0]["wave"], "c02-high")
                for i in range(0, 104, 8):
                    group = rows[i:i + 8]
                    self.assertEqual([x["seed"] for x in group], self.report["seeds"])
                    self.assertEqual(len({x["wave"] for x in group}), 1)
                    for x in group:
                        self.assertEqual(len(x["k16"]), 20)
                        self.assertTrue(all(type(v) is int and 0 <= v <= 16 for v in x["k16"]))
                        self.assertEqual(x["k512"], [32 * v for v in x["k16"]])
                    if method == "pooled25":
                        self.assertEqual([sum(k) for k in zip(*(x["k16"] for x in group))], [32] * 20)
                ks = [v for x in rows for v in x["k16"]]
                self.assertAlmostEqual(sum(ks) / 33280, details["summary"][method]["fraction"])
                if method == "dynamic":
                    self.assertEqual([ks.count(k) for k in range(17)], details["k_histogram"])
            self.assertGreater(details["pooled_partner_changed"], 0)
            self.assertLessEqual(details["pooled_partner_changed"], 2080)

    def test_figure_curves(self):
        chart = ET.parse(DATA / "frontier.svg")
        panels = (("L128", .32, .40), ("L384", .31, .36), ("N128", .03, .21), ("N384", .03, .18))
        for i, (key, low, high) in enumerate(panels):
            details = self.report["results"][key]["frontier"]
            for name, column in (("uniform", 1), ("fixed", 3), ("dynamic", None)):
                points = details["learn"]["curve"] if column is None else [
                    (x[0], x[column]) for x in details["fixed"]]
                figure = chart.find(f".//{{*}}polyline[@id='{key}-{name}']")
                coords = figure.get("points").split()
                self.assertEqual(len(points), len(coords))
                for (rate, loss), xy in zip(points, coords):
                    x, y = map(float, xy.split(","))
                    self.assertAlmostEqual(x, 86 + 580 * (i % 2) + 478 * rate, delta=.00501)
                    self.assertAlmostEqual(y, 182 + 304 * (i // 2) + 202 * (high - loss) / (high - low), delta=.00501)

    def test_counterexamples_remain_visible(self):
        r = self.report["results"]
        for key in ("L128", "L384", "N128", "N384"):
            d = r[key]["summary"]["dynamic"]
            self.assertLess(d["paired95"][0], 0)
            self.assertGreater(d["paired95"][1], 0)
            self.assertEqual(d["vs_uniform25"] > 0, key[0] == "N")
        self.assertEqual(sum(p["fraction"] == 0 for p in r["N384"]["policies"]), 73)
        self.assertLess(r["L384"]["summary"]["same_physical"]["path"], r["L384"]["summary"]["dynamic"]["path"])


@unittest.skipUnless(HAVE_NUMPY, "NumPy for model and mask tests")
class Allocation(unittest.TestCase):
    def test_replay(self):
        b.verify(DATA)

    def test_threshold_is_private(self):
        head = read(DATA / "heads.json")["heads"]["L384"]
        x = np.random.default_rng(111).normal(size=(8, 512, 39))
        x[..., b.WHOLE] = x[..., b.WHOLE] * head["whole"]["sd"] + head["whole"]["mean"]
        original = b.decide(x, head)
        self.assertTrue(original.any() and (~original).any())
        np.testing.assert_array_equal(b.decide(x[:1], head), original[:1])
        np.testing.assert_array_equal(b.decide(x[::-1], head), original[::-1])
        x[1:] += 25
        np.testing.assert_array_equal(b.decide(x, head)[0], original[0])
        self.assertFalse(b.decide(x, head, 0).any())
        self.assertTrue(b.decide(x, head, 64).all())
        scores = np.array([0., 2., 2., 3.])
        self.assertEqual(b.threshold(scores, 1, [None, 2.]).tolist(), [False, True, True, True])

    def test_coverage_exact_for_extremes_and_ties(self):
        events = np.zeros((17, 16))
        events[:, :4] = 2
        events[:, 4:6] = 1
        k = np.arange(17)[:, None]
        p = b.event_expected(events, k)
        np.testing.assert_allclose(p[2, :4], .5)
        np.testing.assert_allclose(p[5, 4:6], .5)
        np.testing.assert_allclose(p[12, 6:], .6)
        for fraction in (0., .5, 1.):
            cover = b.protected(np.tile(np.arange(16.), (17, 1)), events, k, fraction)
            np.testing.assert_allclose(cover.sum(1, keepdims=True), k)
            np.testing.assert_allclose(cover[:, :6], p[:, :6])
            if fraction == 0:
                np.testing.assert_allclose(cover, p)


if __name__ == "__main__":
    unittest.main()
