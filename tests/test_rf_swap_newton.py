"""Pure standard library checks on the fixed-timestep exchange study."""
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import rf_swap_newton as study
from tools import rf_swap_newton_summary as summary


class NewtonSwapTest(unittest.TestCase):
    def test_input_order(self):
        expected = []
        class ReachedArchive(Exception):
            pass
        def inspect_path(file, *, allow_pickle):
            self.assertFalse(allow_pickle)
            self.assertEqual(file,expected[-1])
            raise ReachedArchive
        modules = {"numpy": SimpleNamespace(load=inspect_path), "torch": SimpleNamespace(),
                   "p08.v3_solver_test": SimpleNamespace(digest=None)}
        # The receipt check hashes the local weights, absent in the offline CI job.
        root = summary.ROOT/"data/rf_tolerance/d54"
        for mode in summary.NPC:
            for low in summary.LOWS:
                for offset in study.OFFSETS:
                    expected.append(root/f"{mode}-{offset}.npz")
                    row = json.loads(expected[-1].with_suffix(".json").read_bytes())
                    with (patch.dict(sys.modules,modules),
                          patch.object(study,"sha",return_value=row["sha256"]["checkpoint"]),
                          self.assertRaises(ReachedArchive)):
                        study.panel(root,mode,low,offset)

    def test_archived_aggregation(self):
        rebuilt = summary.build()
        self.assertEqual(rebuilt,json.loads(summary.PATH.read_bytes()))
        for record in rebuilt["comparisons"].values():
            for ref in ("N12","N10"):
                values = record[ref]
                self.assertEqual(values["swaps"],19968)
                self.assertEqual(values["anchors"],156)
                self.assertEqual(values["blocks"],39)
                for row in values["methods"].values():
                    self.assertLessEqual(row["wins_signed"]+row["losses_signed"],39)
                    self.assertLessEqual(row["median_D"],row["worst_D"])

    def test_reject_mislabeling(self):
        raw = json.loads((summary.FOLDER/"coupled-N6.json").read_bytes())
        for mutate in (
            lambda r: r["held_out"]["32"].update(offset=16),
            lambda r: r["held_out"]["32"].update(panel_sha256="00"*32),
            lambda r: r["held_out"]["32"]["choices"]["low"].update(newton=0),
            lambda r: r["held_out"]["32"]["choices"]["td"]["N10"][0].__setitem__(0,-1.),
            lambda r: r["held_out"]["32"]["opportunity"]["N10"][0].__setitem__(4,-1),
            lambda r: r.update(low="N4"),
        ):
            record = json.loads(json.dumps(raw))
            mutate(record)
            with self.assertRaises(ValueError):
                summary.check(record,"coupled","N6")

    def test_fixed_controls(self):
        for mode in summary.NPC:
            a,b = [json.loads((summary.FOLDER/f"{mode}-{k}.json").read_bytes()) for k in summary.LOWS]
            for offset in summary.SPLITS:
                left,right = [x["held_out"][offset]["choices"] for x in (a,b)]
                self.assertEqual(left["high"],right["high"])
                for name in ("event","exchange",*summary.DRAWS):
                    self.assertEqual(left[name]["mask_sha256"],right[name]["mask_sha256"])


if __name__=="__main__":
    unittest.main()
