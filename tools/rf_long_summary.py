"""Reconcile locked Go2 restart scores and summarize the six training pairs.

Only compact evidence is read. No physics, model downloads or GPU access.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.rf_long_eval import MATRIX
from tools.rf_long_inputs import validate

BASE = ROOT / "data/rf_long_eval"
SEEDS = tuple(range(8011,8017))
IDENTITY = ("name","train","seed","source","actor","checkpoint","initial","schedule")
GROUPS = ("stop_short","stop_long","load","bias","unseen_combo")
TRACE = {"qpos","qvel","ctrl","fz","torque","normalized_actor","warning"}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_cases(r):
    x, stops, all384 = r["cases"], r["stops"], r["all384"]
    check(len(x["world"]) == stops["n"] == 320 and all(len(v)==320 for v in x.values())
          and x["world"] == list(range(64,384)), "case identity")
    check(all384["n"] == 384 and all384["completed"]+all384["failed"] == 384, "full denominator")
    check(r["physics_steps_including_excluded_tail"] == 23040000 and r["max_target_error_rad"] < 3e-5
          and 384 <= r["obs_verified"] <= 230400, "action clock")
    check(set(r["trace_sha256"]) == TRACE and all(len(bytes.fromhex(h)) == 32
          for h in r["trace_sha256"].values()), "trace bindings")
    for i in range(320):
        check(0 <= x["first"][i] <= 600 and
              (x["first"][i] == 600) == (x["reason"][i] == 0) == bool(x["full"][i]), "termination")
        check(0 <= x["stop"][i] < x["restart"][i] and x["restart"][i]+75 <= 600, "schedule")
        passed = all(x[k][i] for k in ("full","before","dense_settled","speed","progress","position_ok"))
        check((passed and x["post_switch_count"][i]>0) == bool(x["exchange_joint"][i]),"strict event")
    for key in ("full","before","dense_settled","speed","progress","position_ok","exchange_joint"):
        check(sum(x[key]) == stops[key], "stop count "+key)
    check(sum(v>0 for v in x["post_switch_count"]) == stops["post_switch"], "switch count")
    check(stops["exchange_joint"] == r["strict"],"strict total")
    for offset,group in enumerate(GROUPS):
        for side, suffix in enumerate(("left","right")):
            block = r["by_group"][group+"_"+suffix]
            start = 64*offset+32*side
            check(block["n"]==32 and block["exchange_joint"]==sum(x["exchange_joint"][start:start+32]),
                  "stratum total")
    for reason,bit in (("fall",1),("joint_limit",2),("nonfinite",4)):
        check(sum(bool(v & bit) for v in x["reason"]) == stops[reason] <= all384[reason], "failure count")


def read_panel(folder, models):
    summary = load(folder/"summary.json")
    check(summary["schema"] == "rf-long-eval-1" and summary["matrix"] == MATRIX
          and summary["training_updates"] == 0 and summary["script"] == digest(ROOT/"tools/rf_long_eval.py")
          and (summary["panel"],summary["arm"],summary["solver"]) == ("straight","coupled","fixed"),
          "protocol mismatch")
    check(summary["source"]["adapter"]==digest(ROOT/"robofidelity/rf_train.py")
          and summary["source"]["source_manifest"]==digest(ROOT/"data/sources.json")
          and summary["source"]["go2_bundle"]==load(ROOT/"data/bundles.json")["bundles"]["go2-inputs.zip"]["sha256"]
          and (summary["mujoco"],summary["mjwarp"],summary["warp"])==("4.0.0","4.0.0","1.20.0"),
          "solver or input mismatch")
    check(all(summary["construction_calls"][k] > 0 for k in ("order","cone","grad")), "missing hook")
    names = [m["name"] for m in summary["models"]]
    check(names == [name for w in summary["waves"] for name in w["names"]]
          and len(names)==len(set(names)), "wave binding")
    check(all(w["worlds"]==384*len(w["names"]) and w["loop_s"]>0 for w in summary["waves"]), "wave size")
    lanes = {name:i for w in summary["waves"] for i,name in enumerate(w["names"])}
    rows = {}
    for meta in summary["models"]:
        name = meta["name"]
        check(name in models, "unexpected actor")
        f = folder / (name+".json")
        check(digest(f) == meta["sha256"], "record hash")
        row = load(f)
        check(all(row[k] == meta[k] == models[name][k] for k in IDENTITY), "checkpoint mismatch")
        check(row["lane"] == lanes[name] and row["strict"] == meta["strict"]
              and row["all384"] == meta["all384"], "model result mismatch")
        verify_cases(row)
        rows[name] = row
    return rows


def paired_counts(x,y):
    pairs = list(zip(x,y,strict=True))
    lost = sum(a and not b for a,b in pairs)
    gained = sum(b and not a for a,b in pairs)
    return dict(n=len(x),stock=sum(x),fixed=sum(y),lost=lost,gained=gained,
                delta_pp=100*(gained-lost)/len(x))


def paired(old,new):
    check(all(old[k] == new[k] for k in ("seed","initial","schedule")), "unmatched seed")
    x, y = old["cases"],new["cases"]
    check(all(x[k] == y[k] for k in ("world","stop","restart")), "different scenario")
    def strict(start,end):
        return paired_counts(x["exchange_joint"][start:end], y["exchange_joint"][start:end])
    sections = {name:strict(64*i,64*(i+1)) for i,name in enumerate(GROUPS)}
    return dict(seed=old["seed"],strict=strict(0,320),groups=sections,
                fell_all384=[r["all384"]["fall"] for r in (old,new)],
                failure_phase={r["train"]:fall_phase(r) for r in (old,new)},
                control_events={k:[r["stops"][k] for r in (old,new)]
                                for k in ("full","dense_settled","speed","position_ok","post_switch")})


def fall_phase(row):
    x = row["cases"]
    fields = ("fall_pre","fall_wait","fall_early","fall_late")
    counts = dict.fromkeys(fields,0)
    ticks = []
    for first, reason, stop, restart in zip(x["first"],x["reason"],x["stop"],x["restart"],strict=True):
        if reason & 1:
            stage = (first>=stop)+(first>=restart)+(first>=restart+75)
            counts[fields[stage]] += 1
            ticks.append(first+1)
    check(all(row["stops"][k]==counts[k] for k in fields),"first fall time")
    return dict(**counts, nonstop_falls=row["all384"]["fall"]-len(ticks),
                stop_cases_fallen=len(ticks), stop_fall_endpoint_ms=(
                    [20*min(ticks),20*statistics.median(ticks),20*max(ticks)] if ticks else None))


def analyze(base=BASE):
    manifest = load(base/"inputs.json")
    validate(manifest)
    models = {x["name"]:x for x in manifest["models"]}
    expected = {f"{k}-{s}" for s in SEEDS for k in ("stock","fixed")}
    check(set(models)==expected and len(manifest["models"])==12, "six paired training seeds required")
    rows = read_panel(base,models)
    check(set(rows)==expected, "missing evaluation")
    pairs = [paired(rows[f"stock-{s}"],rows[f"fixed-{s}"]) for s in SEEDS]
    delta = [r["strict"]["delta_pp"] for r in pairs]
    means = {str(seed):statistics.mean(delta[:i]+delta[i+1:]) for i,seed in enumerate(SEEDS)}
    grouped = {}
    for group in GROUPS:
        stats = [r["groups"][group] for r in pairs]
        grouped[group] = {k:sum(x[k] for x in stats) for k in ("n","stock","fixed","lost","gained")}
    checks = {}
    bulk = load(base/"summary.json")
    check([w["worlds"] for w in bulk["waves"]]==[4608],"unexpected main batch")
    for tag,seed in (("solo",8013),("solo15",8015)):
        single = load(base/tag/"summary.json")
        check(single["seeds"] == [seed] and all(single[k]==bulk[k] for k in
              ("device","torch","numpy","mjwarp","mujoco","warp","matrix","script","source")),
              "separate evaluator identity")
        check(all(w["worlds"]==384 for w in single["waves"]), "expected one actor per solo wave")
        # The separate 8013 comparison uses the independent ordered checkpoint.
        # Its actor agrees with the long-F actor, the enclosing .pt does not.
        independent = {k:v for k,v in models.items() if v["seed"]==seed}
        if seed == 8013:
            origin = load(ROOT/"data/v3_long/control/restart_diagnostic.json")["proposed_only"]
            for job in origin["jobs"]:
                name = job["train"]+"-8013"
                check(models[name]["actor"]==job["actor_hash"],"different independent actor")
                independent[name] = dict(models[name],checkpoint=job["checkpoint_sha256"])
        separate = read_panel(base/tag,independent)
        check(set(separate) == set(independent), "missing separate run")
        for name,row in separate.items():
            full = rows[name]
            checks[name] = dict(mismatched_traces=sorted(k for k in TRACE
                                if row["trace_sha256"][k]!=full["trace_sha256"][k]),
                                solo_sha256=digest(base/tag/(name+".json")),
                                strict=row["strict"],fell=row["all384"]["fall"],
                                same_actor=row["actor"]==full["actor"],
                                same_checkpoint=row["checkpoint"]==full["checkpoint"],
                                cases_equal=row["cases"]==full["cases"],
                                all384_equal=row["all384"]==full["all384"])
            if seed == 8013:
                previous = load(ROOT/"data/restart_cross/records"/(row["train"]+"-fixed-1.json"))
                check(previous["actor"]==row["actor"] and previous["checkpoint"]==row["checkpoint"]
                      and previous["matrix"]==MATRIX, "cross-stack identity")
                prev = previous["cases"]["exchange_joint"]
                current = row["cases"]["exchange_joint"]
                contrast = paired_counts(prev,current)
                checks[name]["prior_stack"] = dict(earlier=sum(prev),current=sum(current),
                                                    lost=contrast["lost"],gained=contrast["gained"])
    return dict(schema="rf-long-paired-1",summary_sha256=digest(base/"summary.json"),
                inputs_sha256=digest(base/"inputs.json"),pairs=pairs,groups=grouped,solo=checks,
                mean_delta_pp=statistics.mean(delta),median_delta_pp=statistics.median(delta),
                improved=sum(x>0 for x in delta),tied=sum(x==0 for x in delta),worse=sum(x<0 for x in delta),
                leave_one_seed_out_mean_pp=means,
                pooled={k:sum(r["strict"][k] for r in pairs) for k in ("n","stock","fixed","lost","gained")},
                events_all384={k:{v:sum(rows[f"{k}-{s}"]["all384"][v] for s in SEEDS)
                                  for v in ("n","completed","fall","joint_limit","nonfinite","warnings")}
                               for k in ("stock","fixed")})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    report = analyze(args.base)
    path = args.base / "paired.json"
    if args.write:
        with path.open("x",encoding="utf8") as f:
            f.write(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n")
    elif path.exists():
        check(load(path)==report, "stale paired results")
    print(json.dumps({k:v for k,v in report.items() if k!="pairs"},indent=2))


if __name__ == "__main__":
    main()
