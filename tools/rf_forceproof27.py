"""Compare two force readouts against one reference without inventing unrecorded pairings."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics as st
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import rf_review27 as review, rf_readout27 as force, rf_nativeproof27 as native
from tools.rf_pool import check, sha

N = 32*512
PAIRS = (("high","hi-mean"), ("mid-last","mid-mean"), ("low","low-mean"), ("energy","energy-mean"))
WORK = {"high":(16384,1638400), "mid-last":(0,819200), "low":(0,327680), "energy":(4096,655360)}


def joint(n, a, b, changes):
    """2x2 table. Reference a, candidate b, disagreement count changes."""
    check(all(type(x) is int and 0 <= x <= n for x in (a,b,changes)) and
          (a+b-changes) % 2 == 0, "invalid binary margins")
    yes = (a+b-changes)//2
    row = (yes, a-yes, b-yes, n-(a+b-yes))
    check(min(row) >= 0 and sum(row) == n, "impossible binary counts")
    return row


def bounds(n, a, b, c, d, ab, ac, bd, cd):
    """Sharp A-D Hamming range given four edge tables. No assumption about B-C or independence."""
    def overlap(m, left, right):
        inside_a, outside_a, _, _ = joint(n,a,m,left)
        inside_d, outside_d, _, _ = joint(n,d,m,right)
        lo = max(0,inside_a+inside_d-m)+max(0,outside_a+outside_d-(n-m))
        hi = min(inside_a,inside_d)+min(outside_a,outside_d)
        return lo,hi
    x,y = overlap(b,ab,bd)
    u,v = overlap(c,ac,cd)
    lo,hi = max(x,u),min(y,v)
    check(lo <= hi, "incompatible witnesses")
    return a+d-2*hi,a+d-2*lo


def row(z, sub):
    t, iv = z["table"], z["intervention"]
    vals = [t[k] for k in ("40-last","40-mean",f"{sub}-last",f"{sub}-mean")]
    a,b,c,d = (v["swaps"] for v in vals)
    ab, cd = iv["40"]["swap_changes"], iv[str(sub)]["swap_changes"]
    ac, bd = vals[2]["flips"], vals[3]["flips"]
    check(z["support_bits"] == N*40 and vals[0]["state"] == vals[1]["state"] and
          vals[2]["state"] == vals[3]["state"] and vals[2]["terminals"] == vals[3]["terminals"] and
          all(y["substeps"] == N*10*s and len(y["actor"]) == 2 for y,s in zip(vals,(40,40,sub,sub))),
          "force readout changed state or budget")
    lo,hi = bounds(N,a,b,c,d,ab,ac,bd,cd)
    return dict(fine_last=a, fine_mean=b, last=c, mean=d, reference_change=ab, test_change=cd,
                old_errors=ac, matched_mean_errors=bd, common_lower=lo, common_upper=hi,
                matched_last=joint(N,a,c,ac), matched_mean=joint(N,b,d,bd), within=joint(N,c,d,cd),
                actor_sse=[st.mean(x["actor_sse"] for x in y["actor"]) for y in vals[2:]],
                support=[v["support"] for v in vals[2:]], lifted=[v["lifted"] for v in vals[2:]],
                force_mae=[v["force_MAE"] for v in vals[2:]], terminals=vals[2]["terminals"])


def physical(records):
    ages = {}
    for age in force.h.AGES:
        by_step = {}
        for sub in force.SUBS:
            parts = {str(s):row(records[age,s],sub) for s in force.h.TEST}
            out = {}
            for key in next(iter(parts.values())):
                terms = [v[key] for v in parts.values()]
                if isinstance(terms[0], (list,tuple)):
                    fn = st.mean if key in ("actor_sse","force_mae") else sum
                    out[key] = [fn(group) for group in zip(*terms,strict=True)]
                else:
                    out[key] = sum(terms)
            out["certainly_more"] = sum(v["common_lower"] > v["old_errors"] for v in parts.values())
            out["certainly_less"] = sum(v["common_upper"] < v["old_errors"] for v in parts.values())
            out["by_id"] = parts
            by_step[str(sub)] = out
        ages[str(age)] = by_step
    return dict(ages=ages, substeps_per_feedback=list(force.SUBS), event_slots_per_age=N*len(force.h.TEST),
                columns=["both", "only_reference", "only_candidate", "neither"],
                bounds="Compare mean at test step to the original 0.05 ms last reading. Counts only.")


def controls(r, old):
    evidence = {}
    for baseline, mean in PAIRS:
        target = old if baseline != "mid-last" else r
        table = [[0]*8 for _ in range(8)]
        details = {}
        fall_lost = fall_gained = 0
        high, work = WORK[baseline]
        for seed in force.h.TEST:
            orders = []
            for order in force.h.ORDERS:
                cohort = r.receipt(f"control-{seed}-{order}")
                results = cohort["results"]
                pair = []
                for group, name in ((target,baseline),(r,mean)):
                    prefix,exam = ("train","panel") if group is old else ("run","exam")
                    key = f"{seed}-{order}-{name}"
                    tr = group.receipt(f"{prefix}-{key}")
                    panel = group.receipt(f"{exam}-{key}")
                    values = tr["rows"]
                    score = panel["score"]
                    ref = results[name]
                    check(len(values) == 20 and all(v["step"] == u and v["high"] == high and
                          v["substeps"] == work for u,v in enumerate(values,1)) and ref["steps"] == 20*work,
                          "metering")
                    check(panel["weights"] == tr["weights"] ==
                          group.files[f"runs/{prefix}-{key}/actor.pt"]["sha256"] and
                          ref["actor"] == panel["actor"] == values[-1]["actor"] and
                          [score["strict"],score["fall"],score["joint_limit"]] ==
                          [ref["strict"],ref["falls"],ref["limits"]], "panel")
                    pair.append((tr,native.decode(score),score))
                (a,ca,x),(b,cb,y) = pair
                check(a["initial"] == b["initial"] and a["job"]["parent"] == b["job"]["parent"] and
                      a["model"] == b["model"] and b["mean_force"] and not a.get("mean_force",False) and
                      a["rows"][0]["mask"] == b["rows"][0]["mask"], "same initial condition")
                changed = []
                actor = []
                for u,(v,w) in enumerate(zip(a["rows"],b["rows"],strict=True),1):
                    check((v["noise"],v["permutation"]) == (w["noise"],w["permutation"]), "private streams")
                    if v["mask"] != w["mask"]:
                        changed.append(u)
                    if v["actor"] != w["actor"]:
                        actor.append(u)
                check(not changed or baseline == "energy", "fixed requests")
                for first, second in zip(ca,cb,strict=True):
                    table[first][second] += 1
                for before, after in zip(x["reason"],y["reason"],strict=True):
                    fall_lost += int(not (before&1) and (after&1))
                    fall_gained += int((before&1) and not (after&1))
                orders.append(dict(strict=[x["strict"],y["strict"]], falls=[x["fall"],y["fall"]],
                                   first_mask=changed[0] if changed else None,
                                   first_actor=actor[0] if actor else None, changed_masks=len(changed)))
            details[str(seed)] = orders
        check(sum(map(sum,table)) == 2880 and sum(z["falls"][1]-z["falls"][0] for v in details.values()
              for z in v) == fall_lost-fall_gained, "paired case counts")
        evidence[baseline] = dict(mean=mean, by_identity=details, old_to_new=table,
                  lost=sum(table[-1][:-1]), gained=sum(v[-1] for v in table[:-1]),
                  new_falls=fall_lost, avoided_falls=fall_gained)
    return evidence


def run(base):
    r, previous = (review.Batch(base,name) for name in ("readout27","history27"))
    check(set(r.states.values()) == set(previous.states.values()) == {"done"}, "incomplete arms")
    sample = {(a,s):r.receipt(f"physical-{a}-{s}") for s in force.h.TEST for a in force.h.AGES}
    file = ROOT/"data/review27/force-results.json"
    signed = json.loads(file.read_bytes())
    check(signed["complete"] and signed["inputs"][0]["plan"] == r.h, "readout publication")
    physical_data = physical(sample)
    trials = controls(r, previous)
    for arm, item in trials.items():
        group = signed["contrasts"][arm]
        for k in ("strict","falls"):
            for i,m in enumerate((arm,item["mean"])):
                totals = [sum(rows[order][k][i] for rows in item["by_identity"].values()) for order in (0,1)]
                check(totals == group[m][k]["by_order"], "score reconciliation")
    return dict(inputs=[r.info(),previous.info()], signed_result=sha(file),
                physical=physical_data, controls=trials, categories=native.ORDER)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=run(args.directory)
    with args.output.open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,sort_keys=True,separators=(",",":"),allow_nan=False)
        f.write("\n")
