"""Read-only reconciliation of raw compact evaluation and training evidence.

No CUDA, SSH or downloaded models. Optional --write requires a new report path.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import random
import statistics as st
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from robofidelity.six import ARMS,SEEDS,digest,quota
from tools.rf_six_campaign import check,load
from tools.rf_six_evaluate import PANELS,STEPS
BASE=ROOT/"data/six"


def passing(scores,falls):
    check(len(scores)==3 and all(0<=n<=320 for n in scores) and 0<=falls<=1152,"task denominator")
    return sum(scores)>=816 and min(scores)>=256 and falls<=11


def first_pair(flags):
    for a,b in zip(STEPS,STEPS[1:]):
        if flags.get(a) and flags.get(b):
            return [a,b]
    return None


def mask(r,key):
    b=bytes.fromhex(r["mask"][key])
    check(len(b)==40,"expected 320 scenario bits")
    return int.from_bytes(b,"little")


def qualify_row(r):
    a=r["all384"]
    check(len(r["first"])==len(r["reason"])==a["n"]==384,"denominator")
    check(all(0<=t<=600 and (t==600)==(k==0) for t,k in zip(r["first"],r["reason"])),"bad termination")
    check(a["completed"]==r["first"].count(600) and a["failed"]==384-a["completed"],"failures")
    for k,b in (("fall",1),("joint_limit",2),("nonfinite",4)):
        check(a[k]==sum(bool(i&b) for i in r["reason"]),"termination code")
    check(len(r["exchange"])==320 and len(r["hashes"])==7 and
          all(len(bytes.fromhex(h))==32 for h in r["hashes"].values()),"incomplete trajectory evidence")
    actual_full=sum((t==600)<<i for i,t in enumerate(r["first"][64:]))
    check(actual_full==mask(r,"full"),"survival")
    joint=actual_full
    for k in ("before","dense_settled","speed","progress","position_ok"):
        joint &= mask(r,k)
    joint &= sum((x>0)<<i for i,x in enumerate(r["exchange"]))
    check(joint==mask(r,"exchange_joint") and joint.bit_count()==r["strict"],"strict pass")
    check(all(mask(r,k).bit_count()==r["counts"][k] for k in r["mask"]),"summary mismatch")
    check(r["counts"]["switch"]==sum(z>0 for z in r["exchange"]),"switch count")
    check([((joint>>(i*64))&((1<<64)-1)).bit_count() for i in range(5)]==r["groups"],"stratum")
    check(r["max_target_error_rad"]<3e-5 and r["obs_verified"]==sum(min(600,t+1) for t in r["first"]),
          "action verification")


def train(base,arm):
    r=load(base/"training"/(arm+"-512.json"))
    protocol=load(base/"campaign.json")
    initial=load(base/"preflight.json")["initial"]
    check(r["method"]==arm and r["update"]==512 and
          r["worlds"]==4096 and r["total_decisions"]==67108864,"training budget")
    check(r["source"]["source"]==protocol["engine"] and r["source"]["rule"]==
          digest(ROOT/"robofidelity/six.py"),"different implementation")
    check(r["fine_total"]==512*quota(arm)==sum(r["fine_by_position"]) and
          r["physics_per_lane"]==512*512*50*(32+quota(arm)),"physics")
    check(r["elapsed_s"]==r["verified"]["process_s"]>=r["verified"]["loop_s"]>0,"clock")
    check(len(r["learners"])==8,"learner count")
    check(r["archive"]["files"]==100 and len(r["archive"]["sha256"])==64,"archive")
    for seed in map(str,SEEDS):
        x=r["learners"][seed]
        check(x["init"]==initial[seed] and len(x["checkpoints"])==9,"unmatched seed")
        check(x["checkpoints"]["512"]["actor"]==r["verified"]["actor"][seed],"final fingerprint")
        check([w["end"] for w in x["windows"]]==list(STEPS),"training blocks")
        for k in ("falls","joint_limit_events","partial","warn_any","exchange_events"):
            check(x["counts"][k]==sum(w[k] for w in x["windows"]),"training totals")
    return r


def evaluate(base,r,step):
    arm=r["method"]
    file=base/"evaluation"/f"{arm}-{step}.json"
    data=load(file)
    time=load(file.with_suffix(".time"))
    check(digest(file)==time["sha256"] and time["returncode"]==0 and
          time["wall_s"]>=data["elapsed_s"]>=data["loop_s"]>0,"evaluation receipt")
    check(time["source"]==data["script"]==digest(ROOT/"tools/rf_six_evaluate.py")
          and data["runner"]==digest(ROOT/"tools/rf_long_eval.py"),"evaluation source")
    check(data["method"]==arm and data["matrix"]==PANELS and data["update"]==step
          and data["solver"]=="fixed" and data["training_updates"]==0,"evaluation identity")
    check(data["worlds"]==9216 and data["physics_steps"]==552960000 and
          len(data["rows"])==24 and all(v>0 for v in data["calls"].values()),"evaluation coverage")
    if step==512:
        check(data["locked_crosscheck"]==[0,9,18],"missing locked scoring comparison")
    rows={}
    for key,rec in zip(itertools.product(PANELS,SEEDS),data["rows"],strict=True):
        panel,s=key
        check((rec["method"],rec["panel"],rec["seed"],rec["update"])==(arm,panel,s,step),"wrong lane")
        ck=r["learners"][str(s)]["checkpoints"][str(step)]
        check(rec["actor"]==ck["actor"] and rec["checkpoint"]==ck["checkpoint"],"unmatched weights")
        qualify_row(rec)
        rows[key]=rec
    out={}
    for s in SEEDS:
        a=[rows[k,s] for k in PANELS]
        success=[z["strict"] for z in a]
        safety={k:sum(z["all384"][k] for z in a) for k in ("fall","joint_limit","nonfinite","warnings")}
        out[s]=dict(**dict(zip(PANELS,success)),**safety,passed=sum(success),
                    settled=sum(z["counts"]["dense_settled"] for z in a),
                    attained=passing(success,safety["fall"]) and not(safety["nonfinite"] or safety["joint_limit"]))
    return out,time["wall_s"]


def describe(d):
    return dict(mean=st.mean(d),median=st.median(d),min=min(d),max=max(d),sd=st.stdev(d))


def compare(left,right):
    # Percentage points, one pair per starting seed. Intervals are descriptive
    # because an adaptive wave uses one shared time schedule.
    z=[100*(left[i]["passed"]-right[i]["passed"])/960 for i in SEEDS]
    f=[100*(left[i]["fall"]-right[i]["fall"])/1152 for i in SEEDS]
    gen=random.Random(177844)
    bs=sorted(sum(gen.choices(z,k=8))/8 for _ in range(10000))
    return dict(delta_pp=describe(z),fall_delta_pp=describe(f),
                won=sum(v>0 for v in z),tied=z.count(0),lost=sum(v<0 for v in z),
                bootstrap_95_pp=[bs[249],bs[9749]],
                leave_one_out_pp=[(sum(z)-x)/7 for x in z],
                differences_pp=z)


def summarize(base=BASE,arms=ARMS,steps=STEPS):
    table=[]
    final={}
    groups={}
    times={}
    for arm in arms:
        r=train(base,arm)
        milestones={}
        timing={}
        consumed=0.
        for step in steps:
            out,secs=evaluate(base,r,step)
            milestones[step]=out
            consumed+=secs
            train_wall=r["elapsed_s"] if step==512 else r["timing"][str(step)]["from_process_s"]
            timing[step]=dict(train_s=train_wall,eval_s=secs,train_and_eval_s=train_wall+consumed)
            for i,d in out.items():
                table.append(dict(method=arm,update=step,seed=i,**d))
        y=milestones[512]
        final[arm]=y
        group=dict(train_s=r["elapsed_s"],loop_s=r["verified"]["loop_s"],eval_s=consumed,
                   train_and_eval_s=r["elapsed_s"]+consumed,per_seed_card_s=r["elapsed_s"]/8,
                   decisions_s=67108864/r["elapsed_s"],fine_total=r["fine_total"],forced=r["forced"],
                   calibration_s=r["calibration_s"],stops=sum(a["passed"] for a in y.values()),
                   per_panel={p:sum(a[p] for a in y.values()) for p in PANELS},
                   final_qualified=sum(a["attained"] for a in y.values()),
                   safety={k:sum(a[k] for a in y.values()) for k in ("fall","joint_limit","nonfinite","warnings")},
                   per_seed=describe([100*a["passed"]/960 for a in y.values()]),timing=timing)
        group["success_pct"]=100*group["stops"]/7680
        group["fall_pct"]=100*group["safety"]["fall"]/9216
        if tuple(steps)==STEPS:
            hits={i:first_pair({s:z[i]["attained"] for s,z in milestones.items()}) for i in SEEDS}
            group.update(hits=hits,confirmed=sum(bool(v) for v in hits.values()))
            times[arm]={i:(timing[h[0]]["train_and_eval_s"] if h else math.inf) for i,h in hits.items()}
        groups[arm]=group
    if times:
        horizon=min(a["train_and_eval_s"] for a in groups.values())
        for k,by_seed in times.items():
            groups[k]["common_horizon_s"]=horizon
            groups[k]["restricted_mean_s"]=st.mean(min(v,horizon) for v in by_seed.values())
    contrasts={}
    if "learning" in final:
        for k in final:
            if k=="learning":
                continue
            a,b=groups["learning"],groups[k]
            contrasts[k]=dict(**compare(final["learning"],final[k]),
                train_saving_pct=100*(1-a["train_s"]/b["train_s"]),
                full_saving_pct=100*(1-a["train_and_eval_s"]/b["train_and_eval_s"]))
    return dict(schema="rf.six.summary.v1",steps=list(steps),groups=groups,
                learning_minus_reference=contrasts),table


def output(base,summary,table,write):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=table[0],lineterminator="\n")
    w.writeheader()
    w.writerows(table)
    out={"summary.json":json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+"\n",
         "scores.csv":f.getvalue()}
    for name,content in out.items():
        p=base/name
        if write:
            with p.open("x",encoding="utf8",newline="\n") as stream:
                stream.write(content)
        else:
            check(p.read_text(encoding="utf8")==content,"stale result "+name)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=BASE)
    p.add_argument("--write",action="store_true")
    p.add_argument("--final-only",action="store_true")
    args=p.parse_args()
    summary,table=summarize(args.base,steps=(512,) if args.final_only else STEPS)
    if not args.final_only:
        output(args.base,summary,table,args.write)
    print(json.dumps(summary,indent=2))
