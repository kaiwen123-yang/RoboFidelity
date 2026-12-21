"""Offline-only audit for the complete intervention study and the Dec 21 Go2 prefix.
Run inside the pinned D54 import environment with CUDA disabled. No simulations.
"""
from pathlib import Path
import hashlib
import json
import os
import sys
from unittest.mock import patch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def need(cond,label):
    if not cond:raise ValueError(label)


def board(t):
    flags=t["flags"]
    bins=[0]*8
    for line in flags:
        need(len(line)==7,"gates")
        bins[next((k for k,x in enumerate(line) if not x),7)]+=1
    need(sum(bins)==t["denominator"] and bins[-1]==t["success"] and
         t["fall"]==sum(bool(x&1) for x in t["reason"]) and
         t["limit"]==sum(bool(x&2) for x in t["reason"]),"endpoints")
    return dict(pass_count=t["success"],fall=t["fall"],limits=t["limit"],failure=bins[:-1])


def cpu(root):
    from tools import rf_impact_cpu as worker,rf_impact_effects as reg,rf_impact_effects_v2 as v2
    from robofidelity import impact21 as plan
    d=read(root/"cpu-plan.json")
    need(d==worker.design(root) and d["tasks"]==plan.cases(),"CPU configuration")
    for name in ("cpu","effects"):
        need((root/"logs"/(name+".rc")).read_text().strip()=="0","exit code")
    led=read(root/"upload/verified.json")
    reports=root/"results"
    summary=read(reports/"branches-24.json")
    model=read(reports/"effects.json")
    need(model["original"]==sha(Path(reg.__file__)) and model["source"]==sha(Path(v2.__file__)) and
         model["plan"]==summary["plan"]==sha(root/"cpu-plan.json") and
         model["summary"]==sha(reports/"branches-24.json"),"model and aggregation")
    groups={}
    slim=[]
    for g in plan.groups():
        k=plan.key(*g)
        path=root/"cpu"/(k+".json")
        need(model["sources"][k]==sha(path)==led["waves"][k]["record"],"group receipt")
        data=read(path)
        need(worker.group(root,g,d)==data,"repeat masked comparison")
        groups[k]=data
        branches={}
        for arm in plan.ARMS:
            row=read(root/"cpu"/(k+"-"+arm+".json"))
            s=row["signals"]
            roll=row["rows"]
            need(len(roll)==32 and all(x["weights"] for x in roll),"rollout record")
            branches[arm]=dict(small=board(row["tests"]["8"]),final=board(row["tests"]["32"]),
                steps=sum(r["substeps"] for r in roll),clips=s["clip_after"],
                first_loss=s["first_reward"],first_adv=s["first_adv"],
                updates=[roll[i]["weights"] for i in (0,7,31)],delta=roll[0]["delta"],
                train_falls=sum(x["falls"] for x in roll),duration=row["seconds"])
        primary={}
        baseline=branches["minus"]
        for arm in plan.ARMS:
            x=branches[arm]
            change=lambda k:sum((a-b)**2 for a,b in zip(x[k],baseline[k],strict=True))**.5
            primary[arm]=dict(small=x["small"],final=x["final"],steps=x["steps"],
                              first_reward_l2=change("first_loss"),adv_l2=change("first_adv"),
                              changed=[a!=b for a,b in zip(x["updates"],baseline["updates"],strict=True)],
                              clip_delta=x["clips"]-baseline["clips"],train_falls=x["train_falls"])
        asset=led["assets"][k+".zip"]
        need(asset["downloaded"],"readback")
        slim.append(dict(seed=g[0],parent=g[1],order=g[2],key=k,sha=sha(path),choices=data["chosen"],
                         predicted=data["prediction"],arms=primary,asset=[asset["id"],asset["sha256"]]))
    need(list(groups)==summary["groups"] and plan.effect(list(groups.values()))==summary["results"],"estimates")
    with patch.object(reg,"response",v2.response):
        fitted=reg.analyze(reg.make_rows(root,groups))
    need(json.loads(json.dumps(fitted))==model["report"],"reproduce cross fitting")
    for key in ("branches-24.json","effects.json"):
        a=led["assets"][key]
        need(a["downloaded"] and a["sha256"]==sha(reports/key),"summary publication")
    return dict(schema="rf.impact.closure.v1",groups=slim,plan=sha(root/"cpu-plan.json"),
        aggregate=summary["results"],cross={k:v for k,v in fitted.items() if k not in ("models","samples")},
        reports={k:dict(sha=led["assets"][k]["sha256"],verified=led["assets"][k]["verified"])
                 for k in ("branches-24.json","effects.json")},
        scope="192 CPU forks, 4 seeds, two permutations per parent; 18 and 36 evaluation cases. No GPU claim.")


def gpu(base):
    from tools import rf_dec21_clock as clock,rf_dec21_review as old,rf_impact_queue as iq
    from tools.rf_dec20_progress import evaluate
    from tools.rf_behavior_campaign import pins
    from tools import rf_cost_queue,rf_joint_queue,rf_fuse_queue,rf_accel_queue
    import torch
    torch.set_num_threads(1)
    frozen=base/"impact21"
    iq.guard(frozen,iq.design(frozen))
    cost=base/"cost21"
    rf_cost_queue.guard(cost,rf_cost_queue.design(cost))
    for name,fn in (("accel20",rf_accel_queue.plan),("joint20",rf_joint_queue.register),("fuse20",rf_fuse_queue.design)):
        need(fn(base/name)==read(base/name/"plan.json"),"source")
    j=base/"joint20"
    ledger=read(j/"upload/verified.json")
    rows={}
    for name in ["f1-"+a for a in old.ARMS]+["f2-clock","f2-period","f2-protected"]:
        init=read(j/"done"/(name[:3]+("fine" if name.startswith("f1") else "clock")+".json"))["initial"]
        d=read(j/"done"/(name+".json"))
        metrics=evaluate(j,name,True)
        metrics.update(old.throughput(metrics))
        trace=clock.inspect(j,name,init,512)
        need(old.work(j,name,init)["mask"]==trace["mask"] and d["substeps"]==trace["world_steps"]
             and d["mixed"]==trace["mixed"] and d["sustained"]==metrics["confirmed"]
             and d["final_hits"]==metrics["end_hits"] and abs(metrics["accounted"]-d["total_s"])<1e-5,
             "clocks and results")
        asset=ledger["assets"][name+".zip"]
        need(asset["downloaded"] and ledger["waves"][name]["record"]==d["record"],"published record")
        rows[name]=dict(metrics,mixed=trace["mixed"],serial=trace["serial"],high=trace["high"],
                        floor=trace["minimum"][32],world_steps=trace["world_steps"],seeds=d["seeds"],
                        mask=trace["mask"],epoch_s=[v["seconds"] for v in trace["parts"]],
                        asset=[asset["id"],asset["sha256"]])
    need(rf_joint_queue.compare(j,"f1-gray","f1-joint")["exact"],"identity")
    proof=old.validate_tensors(j,rows["f1-gray"]["seeds"])
    init=read(j/"done/f2-clock.json")["initial"]
    prefix=clock.inspect(j,"f2-joint",init,512)
    train=read(j/"logs/f2-joint-train.json")
    rec=read(j/"records/f2-joint.json")
    final=read(j/"run/f2-joint/complete.json")
    need(train["log"]==sha(j/"logs/f2-joint-train.txt") and
         rec["masks"]==final["masks"]==prefix["mask"] and prefix["prefix"]==final["blocks"] and
         rec["substeps"]==prefix["world_steps"] and rec["mixed"]==prefix["mixed"] and
         rec["trial"]==sha(j/"results/f2-joint.json"),"unbound training")
    prefix.update(train=train["seconds"],timer=sha(j/"logs/f2-joint-train.json"),
                  receipt=sha(j/"records/f2-joint.json"),terminal=sha(j/"run/f2-joint/complete.json"))
    earlier={}
    for key in ("behave18","balance20"):
        r=base/key
        pins(r,read(r/"design.json"))
        for p in sorted((r/"analysis").glob("*.json")):
            if p.stem.startswith(("c01","c02")):continue
            control=evaluate(r,p.stem,False)
            earlier[p.stem]=dict(sha=control["sha"],elapsed=control["elapsed"],accounted=control["accounted"],
                confirmed=control["confirmed"],end=control["by_point"][512])
    return dict(schema="rf.go2.dec21.nine.v1",rows=rows,exact=proof,prior=earlier,prefix=prefix,
                scope="Nine complete long jobs and the 512-update f2-joint training record without E12. Co-resident GPU.")


if __name__=="__main__":
    need(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1" and os.environ.get("CODEX_HOOK")=="0","CPU only")
    base=Path(os.environ["RF"])
    data=cpu(base/"impact21") if sys.argv[1]=="cpu" else gpu(base)
    print(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False))
