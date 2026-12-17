"""Verify the D54 hardware evidence without CUDA or NumPy."""
import hashlib
import json
from pathlib import Path
import statistics
import unittest

ROOT = Path(__file__).resolve().parents[1]


def digest(name):
    return hashlib.sha256((ROOT/name).read_bytes()).hexdigest()


def check_blocks(case, obj, base):
    blocks = obj["blocks"]
    keys = obj["timings"].keys()
    case.assertEqual(len(blocks), 16)
    rows = []
    for block in blocks:
        case.assertEqual(len(block), len(keys))
        case.assertEqual({t[0] for t in block}, set(keys))
        case.assertTrue(all(t[1] > 0 and isinstance(t[2], bool) for t in block))
        rows.append({key: ms for key, ms, _ in block})
    for col in zip(*blocks, strict=True):
        case.assertCountEqual([t[0] for t in col], list(keys)*(16//len(keys)))
    for key, summary in obj["timings"].items():
        case.assertEqual(summary["median_ms"], statistics.median(r[key] for r in rows))
        case.assertAlmostEqual(summary["median_saving_pct"],
                               statistics.median(100*(1-r[key]/r[base]) for r in rows))
        case.assertEqual(summary["faster_blocks"], sum(r[key]<r[base] for r in rows))


class Go2Hardware(unittest.TestCase):
    def test_serial_buckets(self):
        for n in (512, 2048, 4096):
            root = ROOT/"data/rf_gpu"
            r = json.loads((root/f"split/w{n}.json").read_bytes())
            b = json.loads((root/f"w{n}-f2.json").read_bytes())
            self.assertEqual(r["source"], digest("tools/rf_split.py"))
            self.assertEqual((r["n"], r["fine"], r["flags"]), (n, n//4, 2))
            self.assertEqual((r["input_code"],r["solver"],r["inputs"]),
                             (b["source"],b["solver_hash"],b["input_digest"]))
            self.assertFalse(any(r["warnings"].values()))
            check_blocks(self, r, "base")
            for field in r["diagnostics"].values():
                self.assertEqual(field["split_vs_scatter"], 0)
                self.assertEqual(field["same_step_split_vs_base"], 0)
            self.assertTrue(all(t[2] for block in r["blocks"] for t in block))

    def test_data_and_timing(self):
        files = sorted((ROOT/"data/rf_gpu").glob("w*-f*.json"))
        self.assertEqual(len(files), 5)
        panel = json.loads((ROOT/"data/bundles.json").read_bytes())["bundles"][
            "learning-panels.zip"]["members"]["sensitivity_sync.npz"][1]
        stack, inputs, seen = set(), set(), set()
        for f in files:
            r = json.loads(f.read_bytes())
            n, flag = r["n"], r["deterministic"]
            seen.add((n, flag))
            self.assertEqual(f.stem, f"w{n}-f{flag}")
            self.assertEqual(r["source"], digest("tools/rf_gpu.py"))
            self.assertEqual(r["panel"], panel)
            self.assertEqual((r["mj"],r["mjwarp"],r["warp"]), ("4.2.0","4.2.0","1.20.0"))
            self.assertEqual(r["onchip_calls_at_capture"], 0 if flag == 7 else 10)
            stack.add((r["xml"],r["solver_hash"],r["gpu"]))
            if n == 512:
                inputs.add(r["input_digest"])
            check_blocks(self, r, "base")
            for row in r["checks"].values():
                self.assertEqual(sum(row["niter_hist"].values()), n*10)
                self.assertEqual(row["warnings"], {"0": n*10})
            if flag:
                self.assertEqual(r["checks"]["base_repeat"]["trace"],r["checks"]["base"]["trace"])
                self.assertTrue(all(t[2] for block in r["blocks"] for t in block))
                for name in ("mix", "mix_alt"):
                    for side in ("high_vs_uniform", "low_vs_uniform"):
                        self.assertTrue(all(v == [0,0,0.] for v in r["checks"][name][side].values()))
            else:
                self.assertNotEqual(r["checks"]["base_repeat"]["trace"],r["checks"]["base"]["trace"])
        self.assertEqual(len(stack), 1)
        self.assertEqual(len(inputs), 1)
        self.assertEqual(seen,{(512,0),(512,2),(512,7),(2048,2),(4096,2)})
