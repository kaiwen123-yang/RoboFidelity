"""Timing an existing work graph must never double-count concurrent workers or grant a speedup."""
from pathlib import Path
import tempfile
import unittest

from tools import rf_finish28 as eta


class Finish(unittest.TestCase):
    def test_prior_rates(self):
        data=eta.status.read(eta.ROOT/"data/review23/cross.json")
        self.assertEqual(tuple(b["go"]["B0"]["worker_window_rate"] for b in data["blocks"].values()),
                         eta.HISTORY_B0)
        self.assertGreater(eta.estimate_wave([]),6800)
        self.assertLess(eta.estimate_wave([]),7000)

    def test_wave_uses_slowest_and_ignores_too_short(self):
        samples=[dict(wave=1,update=101,elapsed_s=15+100*j,first_s=15) for j in (2.,2.3,2.1,2.2)]
        self.assertAlmostEqual(eta.estimate_wave(samples),15+2.3*511+3)
        samples[0]["update"]=3
        self.assertEqual(eta.estimate_wave(samples),eta.estimate_wave([]))

    def test_barrier_gates_and_running_work(self):
        jobs={"a":{}, "b":dict(needs=["a"]),"c":{},"report":dict(after=["a","b","c"])}
        durations={"a":10,"b":5,"c":12,"report":3}
        self.assertEqual(eta.simulate(list(jobs),jobs,{},durations,2,0,100),18)
        self.assertEqual(eta.simulate(list(jobs),jobs,{},durations,1,0,100),30)
        self.assertEqual(eta.simulate(list(jobs),jobs,{},durations,2,7,100),25)
        self.assertEqual(eta.simulate(list(jobs),jobs,{},durations,2,0,100,{"c":12}),27)
        state=dict(a={"state":"running","began":eta.fmt(95)},c={"state":"done"})
        self.assertEqual(eta.simulate(list(jobs),jobs,state,durations,2,0,100),13)
        jobs["a"]["needs"]=["report"]
        with self.assertRaises(ValueError):
            eta.simulate(list(jobs),jobs,{},durations,2,0,100)

    def test_disjoint_paths(self):
        with tempfile.TemporaryDirectory() as work:
            folder=Path(work)
            logs=folder/"logs"
            logs.mkdir()
            (logs/"priced.log").write_text("warning\npriced dynamic 1 64 256 532.96 0\nout\n")
            self.assertEqual(eta.window_elapsed(folder,"priced"),
                             dict(slices=320,total=768,loop_s=532.96))
            (logs/"periodic.log").write_text("periodic direct 0 128 512 372.4 0\n")
            self.assertEqual(eta.window_elapsed(folder,"periodic"),
                             dict(slices=128,total=512,loop_s=372.4))
            for i in range(4):
                path=folder/f"p{i}"
                path.mkdir()
                (path/"blocks.jsonl").write_text('{"update":1,"from_process_s":20}\n')
                (path/"live.json").write_text('{"update":51,"from_process_s":70}')
            self.assertEqual(eta.estimate_wave(eta.workers(folder)),534)

    def test_current_order_is_topological(self):
        cfg=eta.status.read(eta.ROOT/"config/acceleration.json")["current"]["execution_20261227"]
        order=[*cfg["cpu_main_order"],*cfg["cpu_parallel"],*cfg["gpu_order"],cfg["reporter"]]
        self.assertEqual(len(order),len(set(order)))
        for name,ref in cfg["cpu_parallel"].items():
            self.assertGreater(order.index(name),order.index(ref))
        for name,pins in cfg["gpu_cross_dependencies"].items():
            self.assertTrue(all(order.index(ref)<order.index(name) for ref in pins))
        for low,high in eta.RATES.values():
            self.assertLess(low,1)
            self.assertGreater(high,1)

    def test_beijing_midnight(self):
        self.assertEqual(eta.fmt(eta.seconds("2026-12-27T16:00:00+00:00")),"2026-12-28T00:00:00+08:00")
        with self.assertRaises(ValueError):
            eta.seconds("2026-12-28T00:00:00")
