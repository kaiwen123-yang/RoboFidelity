"""Audit CPU counterfactual PPO replays against the original Newton masks."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import rf_swap_newton_summary as old
from tools.rf_swap_newton_summary import digest, require

DIR = ROOT/"data/rf_ppo32"
SUMMARY = DIR/"summary.json"
ORDERS = (27101, 27102)
METHODS = ("low", "high", "event", "velocity", "td", "score", "signed", "no_boundary")
RND = tuple("rnd"+str(j) for j in range(4))
MASKS = METHODS + RND
SIGNALS = ("only_labels", "only_td", "only_swap", "except_swap")
EXTRA = SIGNALS + old.REFS
PAIRS = (("signed", "td"), ("signed", "event"), ("signed", "random"), ("signed", "no_boundary"),
         ("event", "td"), ("event", "velocity"), ("td", "velocity"), ("td", "score"), ("td", "low"))
TIE = 1.e-12


def read(path):
    return json.loads(path.read_bytes())


def calibration(a):
    require(len(a) == 416 and all(len(row) == 16 for row in a), "calibration shape")
    # Each exchange credits one world and debits the other by the same amount.
    for row in a:
        require(all(type(x) in (int, float) and math.isfinite(x) for x in row), "nonfinite gain")
        require(abs(math.fsum(row)) <= 1.e-13 * max(1., sum(map(abs, row))), "unbalanced gains")
    require(any(x != 0 for row in a for x in row), "empty calibration")


def validate(data, previous, offset, calibration_hash, report_hash):
    require(data["schema"] == "rf.replay32.v1", "schema")
    require((data["mode"], data["low"], data["offset"]) ==
            (previous["mode"], previous["low"], int(offset)), "panel ID")
    require(data["development"] == previous["development"]["panel_sha256"] and
            data["input_digest"] == previous["held_out"][offset]["panel_sha256"], "panel digest")
    require(data["source"] == digest(ROOT/"tools/rf_ppo32.py") and
            data["scoring"] == previous["sha256"]["script"] and data["reference_report"] == report_hash and
            data["calibration"] == calibration_hash, "source or input changed")
    require(data["torch"] == previous["torch"] and data["matched_masks"] == list(MASKS), "masks or Torch")
    require((data["steps"], data["batch"], data["minibatch"], data["epochs"]) ==
            ([16384, 16416], [32, 16], 64, 4), "optimization budget")
    require([(v["start"], v["permutation"]) for v in data["runs"]] ==
            [(t, seed) for t in range(0, 416, 32) for seed in ORDERS], "missing or reordered block")
    for rec in data["runs"]:
        for ref in old.REFS:
            row = rec[ref]
            require(math.isfinite(row["norm"]) and row["norm"] > 1.e-10, "reference norm")
            scores = row["relative_pct"]
            require(set(scores) == set(MASKS + EXTRA) and all(math.isfinite(x) and x >= 0 for x in scores.values()),
                    "bad distances")
            require(scores[ref] == 0, "self distance")
        # Both sets of distances must be to the same vectors. Check symmetry
        # and the triangle constraints in absolute units before summarizing.
        def distance(r, k):
            return rec[r]["norm"] * rec[r]["relative_pct"][k] / 100
        side = distance("N10", "N12")
        require(math.isclose(side, distance("N12", "N10"), rel_tol=1.e-10, abs_tol=1.e-16),
                "asymmetric reference distance")
        for key in MASKS + SIGNALS:
            a, b = (distance(r, key) for r in old.REFS)
            require(abs(a-b) <= side + 1.e-13 and side <= a+b+1.e-13, "triangle inequality")


def rank(x, y):
    """Positive when x is closer. Use the historical squared-relative tie scale."""
    d = (y/100)**2 - (x/100)**2
    return int(d > TIE) - int(d < -TIE)


def compare(a, b):
    signs = [rank(x, y) for x, y in zip(a, b, strict=True)]
    return dict(wins=signs.count(1), losses=signs.count(-1), ties=signs.count(0))


def agreement(a, b, u, v):
    signs = [(rank(x, y), rank(s, t)) for x, y, s, t in zip(a, b, u, v, strict=True)]
    return dict(same=sum(x*y > 0 for x, y in signs), reversed=sum(x*y < 0 for x, y in signs),
                any_tie=sum(x*y == 0 for x, y in signs))


def location(i):
    return [int(old.SPLITS[i//13]), i%13]


def extremes(values):
    return dict(median=median(values), worst=max(values), worst_offset_block=location(values.index(max(values))))


def group(previous, rows):
    """Treat two permutations as sensitivity probes on each of 39 time blocks."""
    series = {}
    output = {}
    for ref in old.REFS:
        one, actual, orders = {}, {}, {}
        for name in (*METHODS, "random", *EXTRA):
            keys = RND if name == "random" else (name,)
            if name not in EXTRA:
                one[name] = [median([100*math.sqrt(panel["choices"][k][ref][i][0]) for k in keys])
                             for s in old.SPLITS for panel in [previous["held_out"][s]] for i in range(13)]
            orders[name] = [[median([run[ref]["relative_pct"][k] for k in keys])
                             for run in rows[j::2]] for j in range(2)]
            actual[name] = [(x+y)/2 for x, y in zip(*orders[name], strict=True)]
        series[ref] = actual
        out = dict(methods={}, contrasts={})
        for name, values in actual.items():
            entry = dict(ppo32=extremes(values), per_order=[extremes(v) for v in orders[name]])
            if name in one:
                entry["virtual"] = extremes(one[name])
                entry["ppo32_smaller_than_virtual"] = compare(values, one[name])
            out["methods"][name] = entry
        for a, b in PAIRS:
            key = a+"_vs_"+b
            out["contrasts"][key] = dict(virtual=compare(one[a], one[b]),
                                        ppo32=compare(actual[a], actual[b]),
                                        per_order=[compare(x, y) for x, y in zip(orders[a], orders[b], strict=True)],
                                        order_agreement=agreement(orders[a][0], orders[b][0],
                                                                  orders[a][1], orders[b][1]),
                                        virtual_agreement=agreement(one[a], one[b], actual[a], actual[b]))
        out["signal_contrasts"] = {a+"_vs_"+b: compare(actual[a], actual[b])
                                   for a, b in (("except_swap", "low"), ("only_labels", "only_td"),
                                                ("only_swap", "low"), ("only_td", "low"))}
        out["swap_nonzero_blocks"] = sum(v != 0 for v in actual["only_swap"])
        output[ref] = out
    output["reference_agreement"] = {a+"_vs_"+b: agreement(series["N12"][a], series["N12"][b],
                                                             series["N10"][a], series["N10"][b])
                                     for a, b in PAIRS}
    return output


def build():
    data = dict(schema="rf.ppo32.summary.v1", files={}, panels=3, blocks=39, permutations=list(ORDERS),
                relative_error_unit="percent", squared_relative_tie=TIE, comparisons={})
    for mode in old.NPC:
        anchors = []
        for low in old.LOWS:
            label = f"{mode}-{low}"
            src = old.FOLDER/(label+".json")
            previous = read(src)
            old.check(previous, mode, low)
            cal = DIR/(label+"-calibration.json")
            calibration(read(cal))
            data["files"][cal.name] = digest(cal)
            rows = []
            for offset in old.SPLITS:
                path = DIR/f"{label}-{offset}.json"
                stored = read(path)
                validate(stored, previous, offset, digest(cal), digest(src))
                data["files"][path.name] = digest(path)
                rows.extend(stored["runs"])
            anchors.append([(x[ref]["norm"], *(x[ref]["relative_pct"][k] for k in (*old.REFS, "high")))
                            for x in rows for ref in old.REFS])
            data["comparisons"][label] = group(previous, rows)
        # N8 and the two references are unmodified by the low-arm choice.
        require(anchors[0] == anchors[1], "shared reference or high-arm replay mismatch")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    summary = build()
    if args.save:
        with SUMMARY.open("x", encoding="utf8", newline="\n") as f:
            json.dump(summary, f, allow_nan=False, indent=1)
            f.write("\n")
    else:
        require(summary == read(SUMMARY), "stale summary")
    for label, result in summary["comparisons"].items():
        print(label, "signed vs TD", result["N12"]["contrasts"]["signed_vs_td"])
