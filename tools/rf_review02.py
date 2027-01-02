"""Re-read the closed D54 methods and measure identity-level effects without training."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.rf_pool import read, check, sha
from tools.rf_reconcile26 import STEPS, score, timeline


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def collect(base):
    """Run on the D54 work root, using the already frozen 30th implementation."""
    from robofidelity.guard30 import ARMS
    from tools.rf_wide_eval import reduce

    runs = {}
    by_signature = defaultdict(list)
    individuals = defaultdict(set)
    starts = None
    for batch, arms in ARMS.items():
        root = base / batch
        reg = read(root / "registration.json")
        plan = sha(root / "plan.json")
        end = read(root / "lanes-complete.json")
        check(reg["plan"] == plan == end["plan"], "registration")

        def accepted(key):
            r = read(root / "receipts" / (key + ".json"))
            check(r["plan"] == plan and r["job"] == reg["jobs"][key] and r["id"] == key and
                  r["eligible"] and end["states"][key] == "done", "unqualified input " + key)
            return r

        for arm in arms:
            key = batch + "/" + arm
            train, report = accepted(arm), accepted(arm + "-report")
            check(accepted("gate-" + arm)["eligible"] and train["exact_prefix"], "short pilots")
            if starts is None:
                starts = train["initial"]
            check(train["initial"] == starts and len(starts) == 24, "development identity")
            folder = root / "runs" / arm
            for name in ("physics", "trace", "online"):
                check(train[name] == sha(folder / (name + ".json")), "source digest " + name)
            trace = read(folder / "trace.json")
            courses = trace["trajectory"]
            check(courses.keys() == starts.keys() and len(trace["costs"]) == 512, "training")
            for s, seq in courses.items():
                check(len(seq) == 512, "incomplete learner")
                individuals[s].add(digest(seq))
            tag = digest(courses)
            by_signature[tag].append(key)
            check(sum(v["high"] for v in trace["costs"]) == train["high"], "request count")
            rows, clocks, raw = {}, {}, []
            for u in STEPS:
                label = f"{arm}-u{u}"
                test = accepted(label)
                path = root / "runs" / label / "scores-rows.json"
                check(sha(path) == test["raw"], "changed panel")
                payload = read(path)
                check(payload["mjwarp"] == "4.0.0" and payload["physics_steps"] == 27648*60000
                      and len(payload["rows"]) == 72 and reduce(payload) == test["rows"], "raw E12")
                raw.append(test["raw"])
                rows[u] = {r["seed"]: r for r in test["rows"]}
                check(len(rows[u]) == 24 and {str(s) for s in rows[u]} == starts.keys(), "identities")
                for s, r in rows[u].items():
                    score(r)
                    snap = train["snapshots"][str(s)][str(u)]
                    check(snap["actor"] == r["actor"] and snap["sha256"] == r["checkpoint"]
                          and r["update"] == u, "actor mismatch")
                    clocks[u, s] = test["returned"] - train["started_worker"]
                    check(test["clock"][str(s)] == clocks[u, s], "clock")
            line = timeline(rows, clocks)
            hits = sorted(t for _, t in line["confirmations"].values())
            check(report["n"] == len(hits) and report["t6"] == (hits[5] if len(hits) >= 6 else None)
                  and report["history"] == line["history"], "delivery")
            final = rows[512]
            counts = {f: sum(r[f] for r in final.values())
                      for f in ("strict", "fall", "joint_limit", "nonfinite", "warnings")}
            screen = report["screen"]
            check(all(screen[k] == n for k, n in counts.items()), "final totals")
            runs[key] = dict(plan=plan, trajectory=tag, raw_digest=digest(raw), **counts, n=len(hits),
                             t6=report["t6"], full_s=report["wall_s"], train_s=train["train_s"],
                             selector_s=train["selector_ms"]/1000, phases=train["phases"],
                             charged=screen["online"]["elapsed"], first_use=screen["first_use"]["elapsed"],
                             high=train["high"], fallbacks=train["replays"], retained=line["retained"])
    return dict(runs=runs, distinct_groups=len(by_signature),
                duplicates=[v for v in by_signature.values() if len(v)>1],
                distinct_per_identity={k:len(v) for k,v in individuals.items()},
                starts=digest(starts), panel_rows=len(STEPS)*72*len(runs))


def sensitivity(z):
    """Paired differences are signed counts. Remove one training identity, never one scenario."""
    n = len(z)
    check(n > 1 and all(len(r) == 4 for r in z), "strict / falls / confirmed / retained")
    totals = [sum(col) for col in zip(*z, strict=True)]
    leave_one_out = [[s-max(col), s-min(col)] for s,col in zip(totals,zip(*z, strict=True),strict=True)]
    return dict(n=n, sum=totals, leave_one_out=leave_one_out,
                more_strict=sum(x[0]>0 for x in z), fewer_strict=sum(x[0]<0 for x in z),
                better_no_extra_fall=sum(x[0]>0 and x[1]<=0 for x in z),
                worse_no_fewer_falls=sum(x[0]<0 and x[1]>=0 for x in z))


def effects(report):
    """The four endings are matched counterfactuals on this cohort, never an online feature."""
    seeds = report["by_seed"]
    history = report["paired_prefixes"]["branches"]
    check(len(seeds)==24 and seeds.keys()==history.keys(), "identity coverage")
    rows = defaultdict(list)
    def minus(a,b):
        return [x-y for x,y in zip(a,b,strict=True)]
    for seed,r in seeds.items():
        a = minus(r["early"],r["base"])
        b = minus(r["late_no_early"],r["base"])
        c = minus(r["early_with_late_if_selected"],r["early"])
        d = minus(r["actual"],r["early"])
        check((a,b,c,d)==(r["early_delta"],r["late_without_early"],r["late_delta"],
                          r["real_joint_minus_early"]), "inconsistent pairs")
        check(d==(c if history[seed]["late"] else [0]*4), "endpoint")
        for k,v in zip(("early","late_without_early","late_with_early_rule","selected_second_stage"),
                       (a,b,c,d),strict=True):
            rows[k].append(v)
        if history[seed]["early"] is not None:
            rows["interaction_among_early"].append(minus(c,b))
            rows["before_early_among_early"].append(b)
            rows["after_early_among_early"].append(c)
        else:
            check(c==b and a==[0]*4,"changed untreated history")
    return {k:sensitivity(v) for k,v in rows.items()}


def summarize(observed, evidence):
    check(observed["all_40"].keys() == evidence["runs"].keys(), "all 40")
    for k,r in evidence["runs"].items():
        v = observed["all_40"][k]
        for f,g in (("strict","strict"),("falls","fall"),("confirmed","n"),("retained","retained"),
                    ("high","high"),("online","charged"),("first_use","first_use")):
            check(v[f] == r[g], "source disagreement " + k + " " + f)
    return dict(schema="rf.paired02.v1", unit="same 24 development identities, 512 updates",
                effect_order=["successes","falls","confirmed","retained"],
                interpretation="Leave-one-out changes totals and denominators. Never use it to qualify an arm.",
                effects=effects(observed), evidence=evidence, formal_speedup=None)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "collect":
        result = collect(Path(sys.argv[2]))
    elif len(sys.argv) == 4 and sys.argv[1] == "summarize":
        result = summarize(read(Path(sys.argv[2])),read(Path(sys.argv[3])))
    else:
        raise SystemExit("collect D54_ROOT | summarize OBSERVED.json COLLECTED.json")
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))
