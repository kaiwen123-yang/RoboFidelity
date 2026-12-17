"""Check time-budgeted Go2 evaluations against the same archived control models.

This command uses only the standard library. No training, simulator or GPU.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics as st
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import rf_long_summary as ref

BASE = ROOT / "data/rf_time_quality"
MODES = ("periodic", "clustered", "low")
TRAIN = ("stock", "fixed")
ACTORS = tuple(f"{t}-{s}" for s in ref.SEEDS for t in TRAIN)
MEASURES = ("full", "fall", "speed", "dense_settled", "post_switch", "post_switch_full",
            "position_ok", "exchange_joint")
check, load, sha = ref.check, ref.load, ref.digest


def schedule(mode):
    """Independent reconstruction, including a partial final cycle."""
    check(mode in ("base", *MODES), "unknown schedule")
    fine = {"base":range(600), "periodic":range(0,600,4), "low":(),
            "clustered":[j for i in range(4,600,16) for j in range(i,min(i+4,600))]}[mode]
    selected = set(fine)
    substeps = [10 * (10 if t in selected else 5) for t in range(600)]
    return dict(fine_indices=list(fine),fine_count=len(fine),coarse_count=600-len(fine),
                first_592_fine=sum(i<592 for i in fine),last_8_fine=sum(i>=592 for i in fine),
                first_592_steps=sum(substeps[:592]),last_8_steps=sum(substeps[592:]),
                world_steps=sum(substeps),actor_steps=384*sum(substeps),
                total_steps=len(ACTORS)*384*sum(substeps),
                time_us=sum(n*(200 if t in selected else 400) for t,n in enumerate(substeps)),
                switches=sum(a!=b for a,b in zip(substeps,substeps[1:])))


def verify_schedule(r,mode,baseline):
    check(r["schema"]=="rf-temporal-eval-1" and r["mode"]==mode and
          r["script"]==sha(ROOT/"tools/rf_temporal_control.py")
          and r["runner"]==sha(ROOT/"tools/rf_long_eval.py"),"temporal source binding")
    check(all(r[k]==baseline[k] for k in ("device","matrix","source","solver","panel","training_updates"))
          and r["worlds"]==len(ACTORS)*384 and r["training_updates"]==0,"environment mismatch")
    check(r["force"]=="final pre-integration solve per 2ms"
          and r["warm_start"]=="retained across changes","readout mismatch")
    check(all(r["calls"][k]>0 for k in ("order","cone","grad")), "fixed dispatch")
    check([a["name"] for a in r["actors"]]==list(ACTORS),"actor ordering")
    budget = schedule(mode)
    check(budget["fine_indices"]==r["fine_indices"] and budget["time_us"]==12000000,
          "fine-step schedule")
    check(budget["world_steps"]==r["physics_steps_per_world"],"substep budget")
    check(len(r["clocks"])==2 and [v[0] for v in r["clocks"]]==[32,600],"clock sample indices")
    first,final = r["clocks"]
    check(0<final[1]<=first[1]<=r["worlds"] and
          all(math.isfinite(c[2]) and 0<=c[2]<.012 for c in r["clocks"]),"clock drift")
    check(sum(a["all384"]["completed"] for a in r["actors"])==final[1],"surviving world count")
    return budget


def verify_trial(r,meta,old,mode,budget):
    check(r["timing_mode"]==mode and r["lane"]==old["lane"] and
          all(r[k]==meta[k]==old[k] for k in ref.IDENTITY),"actor binding")
    check(r["physics_steps_including_excluded_tail"]==budget["actor_steps"]
          and 384<=r["obs_verified"]<=230400 and 0<=r["max_target_error_rad"]<3e-5,"lane substeps")
    check(set(r["trace_sha256"])==ref.TRACE and all(len(bytes.fromhex(h))==32
          for h in r["trace_sha256"].values()), "trace binding")
    x,s,a = r["cases"],r["stops"],r["all384"]
    check(a==meta["all384"] and a["n"]==384 and a["completed"]+a["failed"]==384 and
          0<=a["warnings"]<=r["obs_verified"],"population")
    check(s["n"]==320 and all(len(v)==320 for v in x.values())
          and all(x[k]==old["cases"][k] for k in ("world","stop","restart")),"command alignment")
    seen = 0
    for i in range(320):
        first,reason = x["first"][i],x["reason"][i]
        check(0<=first<=600 and 0<=reason<8 and (first==600)==(reason==0)==bool(x["full"][i]),
              "termination record")
        seen += min(first+1,600)
        complete = all(x[k][i] for k in ("full","before","dense_settled","speed","progress","position_ok"))
        check(bool(x["exchange_joint"][i])==(complete and x["post_switch_count"][i]>0),"strict verdict")
    check(64<=r["obs_verified"]-seen<=64*600 and 0<=a["completed"]-sum(x["full"])<=64,
          "no-stop denominator")
    for k in ("full","before","dense_settled","speed","progress","position_ok","exchange_joint"):
        check(s[k]==sum(x[k]),"retained count "+k)
    check(s["exchange_joint"]==r["strict"]==meta["strict"],"strict count")
    for k,flag in (("fall",1),("joint_limit",2),("nonfinite",4)):
        check(sum(bool(reason&flag) for reason in x["reason"])==s[k] and 0<=a[k]-s[k]<=64,
              "failure count")
    check(s["post_switch"]==sum(v>0 for v in x["post_switch_count"]) and
          s["post_switch_full"]==sum(v>0 and full for v,full in zip(x["post_switch_count"],x["full"])),
          "exchange visit count")
    for idx,g in enumerate(ref.GROUPS):
        for side,suffix in enumerate(("left","right")):
            b=idx*64+side*32
            item=r["by_group"][g+"_"+suffix]
            check(item["n"]==32 and item["exchange_joint"]==sum(x["exchange_joint"][b:b+32]),
                  "group count")
    ref.fall_phase(r)


def read_mode(base,mode,baseline,old):
    folder = base/mode
    r = load(folder/"summary.json")
    budget = verify_schedule(r,mode,baseline)
    rows = {}
    for meta in r["actors"]:
        name=meta["name"]
        path=folder/(name+".json")
        check(sha(path)==meta["sha256"],"evaluation file checksum")
        row=load(path)
        verify_trial(row,meta,old[name],mode,budget)
        rows[name]=row
    check(sum(row["physics_steps_including_excluded_tail"] for row in rows.values())==budget["total_steps"],
          "whole batch substeps")
    # Non-stop cases retain counts only, so their survival at decision 32 is bounded.
    nstop=sum(sum(t>=32 for t in u["cases"]["first"]) for u in rows.values())
    nfull=sum(u["all384"]["completed"]-u["stops"]["full"] for u in rows.values())
    check(nstop+nfull<=r["clocks"][0][1]<=nstop+64*len(rows),"early survivors")
    budget.pop("fine_indices")
    budget.update(clocks=r["clocks"],summary_sha256=sha(folder/"summary.json"))
    return rows,budget


def event(x,k):
    if k=="full592":
        return [t>=592 for t in x["first"]]
    if k=="fall592":
        return [t<592 and bool(r&1) for t,r in zip(x["first"],x["reason"])]
    if k=="fall":
        return [bool(r&1) for r in x["reason"]]
    if k in ("post_switch","post_switch_full"):
        return [u>0 and (full or k=="post_switch") for u,full in zip(x["post_switch_count"],x["full"])]
    return x[k]


def tail(r):
    """First is a zero-based action index. 600 denotes no termination."""
    x = r["cases"]
    n = sum(event(x,"full592"))
    early = sum(event(x,"fall592"))
    late = sum(592<=t<600 and bool(c&1) for t,c in zip(x["first"],x["reason"]))
    full = sum(x["full"])
    check(n>=full and early+late==r["stops"]["fall"],"tail accounting")
    return dict(fall_first592=early,fall_last8=late,full592=n,full600=full,
                lost_completion_last8=n-full,strict600=r["strict"],
                strict592_upper=r["strict"]+n-full,
                nonstop_fall600=r["all384"]["fall"]-early-late)


def compare_bits(first,second):
    pairs=list(zip(first,second,strict=True))
    off=sum(bool(x) and not y for x,y in pairs)
    on=sum(not x and bool(y) for x,y in pairs)
    return dict(left=sum(first),right=sum(second),off=off,on=on,changed=off+on)


def compare_one(old,new):
    x,y=old["cases"],new["cases"]
    check(all(old[k]==new[k] for k in ref.IDENTITY),"different models")
    events={k:compare_bits(event(x,k),event(y,k)) for k in (*MEASURES,"full592","fall592")}
    by_group={g:compare_bits(x["exchange_joint"][64*i:64*i+64],y["exchange_joint"][64*i:64*i+64])
              for i,g in enumerate(ref.GROUPS)}
    endpoint = dict(
        first_changed=sum(a!=b for a,b in zip(x["first"],y["first"])),
        reason_changed=sum(a!=b for a,b in zip(x["reason"],y["reason"])),
        earlier=sum(b<a for a,b in zip(x["first"],y["first"])),
        later=sum(b>a for a,b in zip(x["first"],y["first"])),
        switch_count_changed=sum(a!=b for a,b in zip(x["post_switch_count"],y["post_switch_count"])))
    return dict(events=events,strict_by_group=by_group,endpoint=endpoint,
                strict_delta_pp=100*(new["strict"]-old["strict"])/320,
                falls_delta=new["all384"]["fall"]-old["all384"]["fall"],
                same_traces=sorted(k for k in ref.TRACE if old["trace_sha256"][k]==new["trace_sha256"][k]))


def pooled(rows):
    return {k:sum(r[k] for r in rows) for k in rows[0]}


def contrast(first,second):
    pairs = {name:compare_one(first[name],second[name]) for name in ACTORS}
    grouped = {}
    for tag in TRAIN:
        group = [pairs[f"{tag}-{s}"] for s in ref.SEEDS]
        ds = [p["strict_delta_pp"] for p in group]
        grouped[tag] = dict(
            events={k:pooled([p["events"][k] for p in group]) for k in (*MEASURES,"full592","fall592")},
            strict_by_group={g:pooled([p["strict_by_group"][g] for p in group]) for g in ref.GROUPS},
            endpoint=pooled([p["endpoint"] for p in group]),
            strict_delta_pp=dict(mean=st.mean(ds),median=st.median(ds),minimum=min(ds),maximum=max(ds),
                                 up=sum(d>0 for d in ds),down=sum(d<0 for d in ds),tied=ds.count(0)))
    return dict(actors=pairs,by_training=grouped)


def analyze(base=BASE):
    manifest=load(ref.BASE/"inputs.json")
    ref.validate(manifest)
    models={m["name"]:m for m in manifest["models"]}
    baseline=load(ref.BASE/"summary.json")
    controls=ref.read_panel(ref.BASE,models)
    check([m["name"] for m in baseline["models"]]==list(ACTORS) and
          [w["worlds"] for w in baseline["waves"]]==[4608],"baseline batch")
    rows={"base":controls}
    info={"base":schedule("base")}
    info["base"].pop("fine_indices")
    info["base"].update(summary_sha256=sha(ref.BASE/"summary.json"))
    for key in MODES:
        rows[key],info[key]=read_mode(base,key,baseline,controls)
    totals={}
    for key,result in rows.items():
        totals[key]={}
        for tag in TRAIN:
            selection=[result[f"{tag}-{s}"] for s in ref.SEEDS]
            totals[key][tag]=dict(all384=pooled([r["all384"] for r in selection]),
                                  tail=pooled([tail(r) for r in selection]),
                                  stops={k:sum(r["stops"][k] for r in selection) for k in MEASURES})
    comparisons={key:contrast(controls,rows[key]) for key in MODES}
    comparisons["periodic_to_clustered"]=contrast(rows["periodic"],rows["clustered"])
    return dict(schema="rf-time-quality-1",seeds=list(ref.SEEDS),matrix=ref.MATRIX,
                inputs_sha256=sha(ref.BASE/"inputs.json"),budgets=info,totals=totals,
                stop_tail={k:{a:tail(r) for a,r in v.items()} for k,v in rows.items()},
                comparisons=comparisons)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=BASE)
    p.add_argument("--write",action="store_true",help="create a new summary.json without overwriting")
    a=p.parse_args()
    output=a.base/"summary.json"
    report=analyze(a.base)
    if a.write:
        with output.open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(report,sort_keys=True,allow_nan=False,indent=1)+"\n")
    else:
        check(load(output)==report,"saved result mismatch")
    for mode,part in report["totals"].items():
        print(mode,report["budgets"][mode]["world_steps"],
              {t:(s["all384"]["fall"],s["stops"]["exchange_joint"]) for t,s in part.items()})


if __name__=="__main__":
    main()
