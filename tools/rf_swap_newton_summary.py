"""Verify frozen Newton exchange receipts and summarize them without Torch."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean, median


ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data/rf_swap_newton"
PATH = FOLDER / "summary.json"
NPC = ("coupled", "peak")
LOWS = ("N6", "N4")
REFS = ("N12", "N10")
SPLITS = ("32", "48", "64")
RULES = ("low", "high", "signed", "no_boundary", "no_history", "unsigned",
         "td", "score", "velocity", "event", "exchange")
DRAWS = tuple(f"rnd{j}" for j in range(32))


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def require(cond, label):
    if not cond:
        raise ValueError(label)


def check(info, mode, low):
    require(info["schema"] == "rf.swap.newton.v1" and info["mode"] == mode, "bad identity")
    require([info[k] for k in ("low","high","reference","sensitivity")] ==
            [low,"N8",*REFS], "wrong solver arms")
    require((info["seed"], info["update"], info["steps_ms"]) == (8011,512,[.2,2,20]), "clock")
    require([info[k] for k in ("steps","block","quota","worlds")] == [416,32,4,16], "dimensions")
    require(info["seeds"] == {"development":84031,"held_out":84032}, "wrong split")
    require(info["tie"] == 1.e-12 and info["epsilon"] == 1.e-20, "numerics")
    require(info["sha256"] == dict(virtual=digest(ROOT/"studies/adaptive/virtual_step.py"),
            swap=digest(ROOT/"tools/rf_swap.py"),script=digest(ROOT/"tools/rf_swap_newton.py")),
            "source changed")
    require(set(info["held_out"]) == set(SPLITS), "missing holdout")
    for offset, panel in {"16":info["development"], **info["held_out"]}.items():
        receipt = json.loads((ROOT/f"data/rf_tolerance/d54/{mode}-{offset}.json").read_bytes())
        require(panel["panel_sha256"] == receipt["sha256"]["outputs"], "wrong panel")
        require(str(panel["offset"]) == offset and panel["swaps"] == 6656, "swap count")
        require(len(panel["baseline_D_N12"]) == 52, "random anchors")
        require(set(panel["outcomes"]) == ({"N12"} if offset=="16" else set(REFS)), "calibration")
        for r, tally in panel["outcomes"].items():
            require(sum(tally.values())==6656 and min(tally.values())>=0, "bad signs")
            norms = panel["reference_norms"][r]
            require(len(norms)==13 and min(norms)>1.e-10, "reference norm")
        if offset == "16":
            require(not panel["opportunity"] and "choices" not in panel, "test scores in fitting")
            continue
        for r in REFS:
            rates = panel["direction"][r]
            require(0<=rates["correct"]<=rates["informative"]<=6656, "invalid direction")
            calls = panel["opportunity"][r]
            require(len(calls)==52, "missing opportunity")
            for at, (layout, i, d, best, count, total, joint) in enumerate(calls):
                require((layout,i)==divmod(at,13) and 0<=count<=128, "anchor index")
                require(d>=0 and max(best,joint)<=d+1.e-14, "invalid gain")
                if r=="N12":
                    require(d==panel["baseline_D_N12"][at], "anchor mismatch")
                    require(total>=0 and (best>info["tie"])==(count>0), "wrong joint intervention")
                else:
                    require(count==panel["opportunity"]["N12"][at][4], "retargeted intervention")
        choices = panel["choices"]
        require(set(choices)==set(RULES+DRAWS), "missing baseline")
        for rule, row in choices.items():
            if rule in ("low","high"):
                arm = low if rule=="low" else "N8"
                require(row["newton"]==receipt["statistics"][arm]["newton"], "iteration total")
                bits = receipt["versus_N12"][arm]
                require(row["N12_event_misses"]==dict(sw=bits["swap"],lk=bits["locked"]), "event total")
            require(len(row["mask_sha256"])==64 and row["newton"]>0, "bad choices")
            for r in REFS:
                require(len(row[r])==13, "missing block")
                for (d,absolute,kl), norm in zip(row[r],panel["reference_norms"][r],strict=True):
                    require(absolute>=0 and math.isfinite(kl) and kl>=-1e-12, "invalid distance")
                    require(math.isclose(d, absolute**2/(norm**2+info["epsilon"]),
                                         rel_tol=1e-10,abs_tol=1e-20), "incorrect normalization")


def summarize(records, ref, tie):
    """One result per treatment, low arm and reference. No cross-policy pooling."""
    panels = [records[k] for k in SPLITS]
    changes = [x for p in panels for x in p["opportunity"][ref]]
    sums = lambda key: sum(p["direction"][ref][key] for p in panels)
    out = dict(blocks=39, swaps=sum(p["swaps"] for p in panels),
               signs={key:sum(p["outcomes"][ref][key] for p in panels)
                      for key in ("improved","worse","tied")},
               correct=sums("correct"), informative=sums("informative"),
               reversals=sum(p["reversals_N12_N10"] for p in panels),
               anchors=len(changes), best_N12_improved=sum(x[3]>tie for x in changes),
               joint_N12_improved=sum(x[6]>tie for x in changes),
               joint_N12_worse=sum(x[6]<-tie for x in changes),
               impossible_additive_gain=sum(x[5]>x[2]+tie for x in changes),
               median_D_before=median(x[2] for x in changes),
               median_D_after_joint=median(x[2]-x[6] for x in changes), methods={})
    def values(name):
        return [v for p in panels for v in p["choices"][name][ref]]
    base = values("signed")
    for key in (*RULES, "random"):
        names = DRAWS if key=="random" else (key,)
        rows = [values(name) for name in names]
        # For each time block take the median across 32 random masks first.
        metrics = [[median(x[i][j] for x in rows) for j in range(3)] for i in range(39)]
        errors = [x[0] for x in metrics]
        event = lambda name,tag: sum(p["choices"][name][ref+"_event_misses"][tag] for p in panels)
        work = [sum(p["choices"][name]["newton"] for p in panels) for name in names]
        out["methods"][key] = dict(median_D=median(errors), mean_D=fmean(errors), worst_D=max(errors),
            median_abs=median(x[1] for x in metrics), median_kl=median(x[2] for x in metrics),
            wins_signed=sum(v[0]+tie < d for v,d in zip(base,errors,strict=True)),
            losses_signed=sum(v[0] > d+tie for v,d in zip(base,errors,strict=True)),
            newton=median(work), swaps_missed=median(event(n,"sw") for n in names),
            locks_missed=median(event(n,"lk") for n in names))
    return out


def build():
    data = dict(schema="rf.swap.newton.summary.v1", inputs={}, comparisons={})
    for mode in NPC:
        for low in LOWS:
            key = f"{mode}-{low}"
            file = FOLDER/(key+".json")
            report = json.loads(file.read_bytes())
            check(report,mode,low)
            data["inputs"][key] = digest(file)
            data["comparisons"][key] = {r:summarize(report["held_out"],r,report["tie"]) for r in REFS}
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save",action="store_true")
    args = parser.parse_args()
    report = build()
    if args.save:
        with PATH.open("x",encoding="utf8",newline="\n") as stream:
            json.dump(report, stream, allow_nan=False, indent=2)
            stream.write("\n")
    else:
        require(report==json.loads(PATH.read_bytes()), "wrong stored summary")
    for key, refs in report["comparisons"].items():
        for r,v in refs.items():
            print(key,r,v["correct"],"/",v["informative"],
                  {k:round(x["median_D"],10) for k,x in v["methods"].items()})
