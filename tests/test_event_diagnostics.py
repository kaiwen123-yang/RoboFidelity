"""No Torch, NumPy or downloaded inputs needed."""
import json
from pathlib import Path
import statistics
import unittest

from tools.event_budget import priority, select
from tools.event_clock import RHO, gae_squared_per_world, ordered_pairs


DATA = Path(__file__).resolve().parents[1] / "data"


class EventDiagnostics(unittest.TestCase):
    def test_opposite_diagonal_and_stop_prefix(self):
        for last, feet in [(-1, (1, 0, 0, 1)), (1, (0, 1, 1, 0))]:
            self.assertEqual(priority(False, 0, last, feet), 2)
            for previous in (0, -last):
                self.assertEqual(priority(False, 0, previous, feet), 0)
            self.assertEqual(priority(True, 90, last, feet), 0)
            self.assertEqual(priority(True, 91, last, feet), 1)

    def test_carry_does_not_spend_from_next_action_or_block(self):
        rows = [[0] * 16 for _ in range(33)]
        for i in (0, 2, 32):
            rows[i] = [1] * 14 + [2, 2]
        masks = select(rows, 8)
        self.assertEqual([sum(masks[i]) for i in (0, 1, 2, 32)], [4, 0, 8, 4])
        self.assertEqual([j for j, flag in enumerate(masks[0]) if flag], [0, 1, 14, 15])
        self.assertEqual(sum(select(rows, exchange_only=True)[1]), 4)

    def test_timestamp_pairing_does_not_reuse_events(self):
        self.assertEqual(list(ordered_pairs([1, 2, 7], [2, 8], 1)), [(1, 2), (7, 8)])
        self.assertEqual(list(ordered_pairs([1, 2, 7], [2, 8], 0)), [(2, 2)])

    def test_one_tick_closed_form(self):
        for k in range(1, 33):
            impulse = [0.] * 64
            impulse[k-1], impulse[k] = 1., -1.
            scale = (1-RHO)**2 if k < 32 else 1
            self.assertAlmostEqual(gae_squared_per_world(impulse), 1 + scale*sum(RHO**(2*j) for j in range(k)))

    def test_block_summaries_and_event_denominators(self):
        report = json.loads((DATA / "event_budget.json").read_bytes())
        for arm, differences, used in [("coupled", 38, 781), ("peak", 12, 682)]:
            split = report[arm]["held_out"]
            rules = split["rules"]
            self.assertEqual(split["differences"]["sw"], differences)
            self.assertEqual(rules["both_cap8"]["used"], used)
            self.assertEqual(rules["both_cap8"]["missed"], {"sw": 0, "lk": 0})
            self.assertEqual(rules["exchange_fill4"]["used"], 4*320)
            for rule in rules.values():
                self.assertEqual(rule["H"]["exchange_mismatch"], rule["missed"]["sw"])
                for key in ("H", "Q" if arm == "coupled" else "F"):
                    summary = rule[key]
                    self.assertEqual(len(summary["blocks_pct"]), 10)
                    for col, values in enumerate(zip(*summary["blocks_pct"], strict=True)):
                        self.assertAlmostEqual(statistics.median(values), summary["median_pct"][col], delta=1.1e-6)
                        self.assertEqual(max(values), summary["max_pct"][col])
