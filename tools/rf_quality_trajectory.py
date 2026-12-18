"""Reconcile consecutive policy updates, budget tapes, diagnostic tasks and criterion transfer."""
from __future__ import annotations
import argparse
import collections
import hashlib
import io
import json
import math
from pathlib import Path
import statistics as ss
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from tools import rf_quality_report as report
from tools.rf_quality_report import (BASE,TEST,QUOTA,METHODS,AXES,STARTS,check,digest,load,save,counts,
                                     check_profile,bundle,sha,key)

MAIN=(128,448)
HEADERS=("before","settled","speed","progress","position","exchange")
DECISIONS=tuple(k for k in QUOTA if k not in ("random","matched"))


def label(s,u,k,m):
    return f"{s}-{u}-{k}-{m}"


def verify_eval(v,n,late):
    keys=("now","lag30","straight")
    offsets=(7,15,31) if late else (3,11,27)
    expected=[[panel,64*g+j*32+offsets[h]] for h,panel in enumerate(keys) for g in range(6) for j in (0,1)]
    if n==18:expected=[x for i,x in enumerate(expected) if i%2==(i//2)%2]
    check(v["ids"]==expected and n==v["total"]==len(v["first"])==len(v["reason"]),"panel")
    check(all((x==600)==(y==0) and 0<=x<=600 and y in (0,1,2,3) for x,y in zip(v["first"],v["reason"])),
          "termination")
    check(v["fall"]==sum(bool(k&1) for k in v["reason"]) and v["limit"]==sum(bool(k&2) for k in v["reason"]),
          "failure counts")
    ids=[i for i,v0 in enumerate(expected) if v0[1]>=64]
    check(v["stops"]==ids and len(ids)==v["denominator"]==len(v["flags"]) and
          all(len(a)==7 and a[0]==(v["first"][j]==600) for j,a in zip(ids,v["flags"])) and
          v["success"]==sum(all(a) for a in v["flags"]),"success")
    return v


def matches(v,subset):
    accepted={tuple(v["ids"][i]):all(a) for i,a in zip(v["stops"],v["flags"])}
    return [accepted[tuple(subset["ids"][i])] for i in subset["stops"]]


def verify(folder,late):
    steps=64 if late else 32
    starts=(448,) if late else MAIN
    prefix="late" if late else "training"
    program="rf_quality_extend.py" if late else "rf_quality_branch.py"
    rows={}
    with bundle(folder,prefix) as z:
        train=json.loads(z.read("train.json"))
        check(train==load(BASE/("late.json" if late else "train.json")) and not train["failed"] and
              len(train["records"])==len(starts)*104,"population")
        check(sha(z.read("models/quality.json"))==digest(BASE/"models/quality.json"),"model")
        for s in TEST:
            for u in starts:
                common={}
                for axis,method in [("H","initial"),("H","high"),*((k,m) for k in AXES for m in (*QUOTA,"low"))]:
                    name=label(s,u,axis,method)
                    raw=z.read("train/"+name+".json")
                    r=json.loads(raw)
                    worker="rf_quality_dispatch.py" if method=="initial" and not late else program
                    check(sha(raw)==train["records"][name] and r["status"]=="finished" and
                          r["source"]==digest(ROOT/"tools"/worker) and
                          r["design"]==digest(BASE/"design.json") and (s,u,axis,method)==
                          (r["seed"],r["update"],r["axis"],r["method"]),"source")
                    check(r["evaluation"]==digest(ROOT/"tools"/("rf_quality_extend.py" if late else "rf_quality_behavior.py")),
                          "assessment source")
                    for k in ("origin","initial","initial_weights"):
                        check(r[k]==common.setdefault(k,r[k]),"different parent")
                    rows[s,u,axis,method]=r
                    if method=="initial":
                        verify_eval(r["panels"]["0"],36,late)
                        continue
                    check(len(r["training"])==steps and r["checkpoint"] and
                          r["model"]==digest(BASE/"models/quality.json") and
                          r["rules"]==digest(ROOT/"tools/rf_quality_rules.py"),"training extent")
                    verify_eval(r["panels"][str(steps//2)],18,late)
                    verify_eval(r["panels"][str(steps)],36,late)
                    for i,w in enumerate(r["training"],1):
                        check(i==w["iteration"],"update order")
                        tape=counts(w["mask"])
                        check_profile(method,tape)
                        check(w["counts"]==tape and w["substeps"]==(51200 if axis!="L" else 25600+50*sum(tape)),
                              "physical clocks")
                        check(common.setdefault(i,(w["noise"],w["permutation"]))==(w["noise"],w["permutation"]),
                              "unpaired random streams")
                    if method=="matched":
                        ref=rows[s,u,axis,"reserve"]
                        check(r["reference"]==train["records"][label(s,u,axis,"reserve")] and
                              all(a["counts"]==b["counts"] for a,b in zip(r["training"],ref["training"])),"tape reuse")
    return rows


def verify_weights(folder,late,rows):
    for u in ((448,) if late else MAIN):
        name="late-weights" if late else "weights-"+str(u)
        with bundle(folder,name) as z:
            for (s,step,k,m),r in rows.items():
                if step!=u or m=="initial":continue
                check(sha(z.read("train/"+label(s,u,k,m)+".pt"))==r["checkpoint"],"saved optimizer")


def stats(rows,late):
    output={}
    steps=64 if late else 32
    for axis in AXES:
        data={}
        for method in ("initial",*METHODS):
            group={(s,u):r for (s,u,k,m),r in rows.items() if k==("H" if method in ("initial","high") else axis)
                   and m==method}
            final={key:r["panels"][str(0 if method=="initial" else steps)] for key,r in group.items()}
            mids={key:r["panels"][str(steps//2)] for key,r in group.items() if method!="initial"}
            why=collections.Counter()
            for v in final.values():
                for flags in v["flags"]:
                    if all(flags):why["passed"]+=1
                    else:why[("unfinished",*HEADERS)[flags.index(False)]]+=1
            events=[w for r in group.values() for w in r["training"]]
            allocations=[c for w in events for c in w["counts"]]
            data[method]=dict(n=len(group),passed=sum(v["success"] for v in final.values()),
                opportunities=len(final)*30,falls=sum(v["fall"] for v in final.values()),
                limits=sum(v["limit"] for v in final.values()),all_worlds=len(final)*36,
                success_pct=100*ss.mean(v["success"] for v in final.values())/30,
                by_start={f"{s}-{u}":v["success"] for (s,u),v in final.items()},first_failure=why,
                by_phase={str(u):100*ss.mean(v["success"] for (s,i),v in final.items() if i==u)/30
                          for u in sorted({u for s,u in group})},
                middle_passed=sum(m["success"] for m in mids.values()) if mids else None,
                passed_both=sum(sum(a and b for a,b in zip(matches(final[key],m),matches(m,m)))
                                for key,m in mids.items()) if mids else None,
                paired_middle_opportunities=len(mids)*15,training_falls=sum(w["falls"] for w in events),
                training_limits=sum(w["limits"] for w in events),training_timeouts=sum(w["timeout"] for w in events),
                physics_per_branch=sum(w["substeps"] for w in events)//len(final),
                forced=sum(w["forced"] for w in events),fine=sum(allocations),histogram=dict(collections.Counter(allocations)),
                choice_ms=1000*sum(w["selector_s"] for w in events)/max(1,len(allocations)),
                wall_s=ss.mean(v["seconds"] for v in group.values()))
        comparisons={}
        for a in QUOTA:
            for b in ("initial","high","random","event","td","blend","matched","physics"):
                if a==b:continue
                delta={n:y-data[b]["by_start"][n] for n,y in data[a]["by_start"].items()}
                comparisons[a+"-"+b]=dict(pp=100*ss.mean(delta.values())/30,
                    wins=sum(v>0 for v in delta.values()),losses=sum(v<0 for v in delta.values()),
                    by_seed={str(s):100*ss.mean(d for k,d in delta.items() if k.startswith(str(s)+"-"))/30 for s in TEST},
                    omit_one={str(s):100*ss.mean(d for k,d in delta.items() if not k.startswith(str(s)+"-"))/30 for s in TEST})
        output[axis]=dict(methods=data,paired=comparisons)
    return output


def concordance(data):
    # Within each common state, does a LOWER risk co-occur with MORE successful stops?
    right=ties=wrong=0
    seed_counts=collections.defaultdict(lambda:[0.,0])
    for s,scores,observed in data:
        for j,a in enumerate(DECISIONS):
            for b in DECISIONS[j+1:]:
                y=observed[a]-observed[b]
                if y==0:continue
                pred=scores[b]-scores[a]
                if abs(pred)<1.e-12:
                    vote=.5;ties+=1
                elif pred*y>0:
                    vote=1.;right+=1
                else:
                    vote=0.;wrong+=1
                seed_counts[s][0]+=vote;seed_counts[s][1]+=1
    return dict(right=right,tied=ties,wrong=wrong,rate=(right+.5*ties)/max(1,right+ties+wrong),
                by_seed={str(s):x/n for s,(x,n) in seed_counts.items()})


def bridge(folder,rows,late):
    """Temporal study. Each forecast is produced from the frozen first window; no updated policies as predictors."""
    import numpy as np
    starts=(448,) if late else MAIN
    p=3 if late else 2
    result={}
    with bundle(folder,"measures") as z,bundle(folder,"labels") as y:
        model=load(BASE/"models/quality.json")
        for axis in AXES:
            methods=collections.defaultdict(list)
            for s in TEST:
                for u in starts:
                    name=key(s,u,p)
                    a=json.loads(z.read("rank/"+name+".json"))
                    i=STARTS.index(224)
                    early=next(v["metrics"] for v in a["results"] if v["start"]==224 and v["axis"]==axis)
                    with np.load(io.BytesIO(y.read("targets/"+name+".npz")),allow_pickle=False) as buf:
                        x=buf[axis+"_x"][32*i:32*(i+1)]
                    forecast=report.recover(x.reshape(-1,42),model["models"][axis])
                    pred=collections.defaultdict(dict);success={}
                    for m in DECISIONS:
                        branch=rows[s,u,axis,m]
                        check(branch["origin"]==json.loads(z.read("targets/"+name+".json"))["receipt"],"pair")
                        first=early[m]
                        check(branch["training"][0]["mask"][:4]==first["mask"][:4],"first action drift")
                        bit=report.decode(first["mask"]).flatten()
                        errors=np.where(bit[:,None],forecast[:,1],forecast[:,0])
                        for j,k in enumerate(model["heads"]):pred["pre_"+k][m]=float(errors[:,j].mean())
                        for j,k in enumerate(a["signals"]):pred["sampled_"+k][m]=first["sums"][j]/512
                        pred["sampled_D"][m]=ss.mean(q[0] for q in first["orders"])
                        pred["sampled_KL"][m]=ss.mean(q[1] for q in first["orders"])
                        success[m]=branch["panels"]["64" if late else "32"]["success"]
                    for k,v in pred.items():methods[k].append((s,v,success))
            result[axis]={k:concordance(v) for k,v in methods.items()}
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--late",action="store_true")
    p.add_argument("--write",action="store_true")
    p.add_argument("--weights",action="store_true")
    a=p.parse_args()
    rows=verify(a.folder,a.late)
    if a.weights:verify_weights(a.folder,a.late,rows)
    y=dict(results=stats(rows,a.late),indicators=bridge(a.folder,rows,a.late))
    dst=BASE/("late-summary.json" if a.late else "interventions.json")
    if a.write:save(dst,y)
    else:check(report.equal(json.loads(json.dumps(y)),load(dst)),"recompute")
    print("verified",len(rows))
