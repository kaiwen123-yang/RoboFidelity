"""Measure costs on frozen inputs and compare private three-update schedules of equal total size."""
from __future__ import annotations

import itertools
import statistics
import time
from pathlib import Path

from robofidelity import price02
from tools import rf_online02 as run,rf_twin02 as probes,rf_isolate02 as iso
from tools.rf_pool import read,write,sha,check
from tools.rf_drift29 import receipt

ROOT=Path(__file__).resolve().parents[1]
DIRECT=("equal","cycle","lottery","value","priced")
SCHEDULES={"price02":DIRECT,"repack02":("waves","dynamic")}


def design(name,reference,upstream,fixture):
    parent="twin02" if name=="price02" else "price02"
    jobs={"compile":dict(kind="kernel",cpu=True,cohort=1,parent="roster02",reference=reference,
                         peer=dict(batch=parent,plan=upstream),fixture=fixture,
                         hold=[f"../{parent}/lanes-complete.json#plan","==",upstream])}
    if name=="price02":
        for order in (1,2):
            jobs[f"meter-{order}"]=dict(kind="clock",python="py42",order=order,needs=["compile"])
        jobs["cost"]=dict(kind="cost",cpu=True,needs=["meter-1","meter-2"])
    else:
        jobs["cost"]=dict(kind="reuse",cpu=True,needs=["compile"])
    methods=SCHEDULES[name]
    def spec(k,n):
        layout=k if name=="repack02" else "direct"
        mode="priced" if name=="repack02" else k
        return dict(kind="pilot" if n==12 else "train",python="py42",seeds=list(run.control.NEW[1]),
                    updates=n,cohort=1,interval=8,rule="signed",layout=layout,arm="priced",
                    route="seven-small",mode=mode,config=k,
                    needs=["compile","cost"] if mode=="priced" else ["compile"])
    for i,order in ((1,methods),(2,methods[::-1])):
        for k in order:
            jobs[f"p{i}-{k}"]=spec(k,12)
    for k in methods:
        jobs[f"gate-{k}"]=dict(kind="gate",config=k,cpu=True,needs=[f"p1-{k}",f"p2-{k}"])
    previous=[]
    for k in methods:
        j=spec(k,512)
        j["needs"].append(f"gate-{k}")
        if name=="price02" and k!="equal":
            j["needs"].append("equal-report")
        j["after"]=previous
        jobs[k]=j
        keys=[]
        for u in run.STEPS:
            key=f"{k}-u{u}"
            jobs[key]=dict(kind="judge",python="py40",source=k,step=u,cohort=1,needs=[k])
            keys.append(key)
        jobs[k+"-report"]=dict(kind="outcome",cpu=True,source=k,needs=[k,*keys])
        previous=[k+"-report"]
    jobs["report"]=dict(kind="summary",cpu=True,after=list(jobs))
    return jobs


def jobs(root):
    def stamp(k):
        d=root.parent/k
        h=sha(d/"plan.json")
        check(read(d/"registration.json")["plan"]==h,"registered input")
        return h
    base=root.parent/"twin02/repo"
    for k in ("tools/rf_online02.py","robofidelity/twin02.py","robofidelity/credit02.py",
              "robofidelity/roll02.py","tools/rf_twin02.py"):
        check(sha(base/k)==sha(ROOT/k),"training source")
    return design(root.name,stamp("roster02"),stamp("twin02" if root.name=="price02" else "price02"),
                  stamp("isolate02"))


def clock(root,folder,j):
    """No PPO. Replay identical fixed parent states at 64, 128 and 256 on the full D54 device."""
    import numpy as np
    import torch as t
    prior=root.parent/"isolate02"
    ref=receipt(prior,"record")
    path=prior/"runs/record/inputs.npz"
    check(sha(path)==ref["inputs"] and ref["plan"]==receipt(root,"compile")["job"]["fixture"],"fixture")
    modes=tuple(price02.OPTIONS)
    with iso.simulator(root,folder,"plain42") as pool, np.load(path,allow_pickle=False) as data:
        s=pool.sim
        s.rule="meter02"
        bank=[{k:t.from_numpy(data[f"{i}-{k}"]).to(pool.device)
               for k in (*s.carry(),"sub","action","bias","down")} for i in range(32)]
        base=bank[0]["sub"]
        check(all(t.equal(d["sub"],base) for d in bank) and base.numel()==24*512,"fixed requests")
        # Thin/extend the same 128 mask. No future input, policy or complication of the timing order.
        rank=base.reshape(24,512).double()+t.from_numpy(np.random.default_rng(270102).random((24,512))).to(pool.device)
        positions=t.argsort(rank,dim=1,descending=True,stable=True)
        masks={}
        for k in modes:
            high=t.zeros((24,512),device=pool.device,dtype=t.bool).scatter_(1,positions[:,:k],True)
            masks[k]=t.where(high.flatten(),10,2).int()
        check(t.equal(masks[128],base),"actual reference")
        seals={}
        def sample(k):
            s.private_quota.fill_(k)
            s.sub.copy_(masks[k])
            begin=pool.sync()
            for d in bank:
                for key,target in s.carry().items():
                    target.copy_(d[key])
                s.pre=s.sub.clone()
                s.step(d["action"],d["bias"],d["down"])
            elapsed=pool.sync()-begin
            if k==128:
                check(all(iso.digest([a[1]])==v["mask"] for a,v in zip(s.ledger,ref["frames"],strict=True)),
                      "original flags")
            r=s.audit()
            check(r["high"]==k*24*32 and r["attempts"]==24*32*(100*k+20*(512-k)),"physical work")
            sig=run.signature([r["request"],r["flags"]])
            check(seals.setdefault(k,sig)==sig,"different replay")
            return dict(quota=k,elapsed_s=elapsed,replays=r["general"],digest=sig)
        warm=[sample(k) for k in modes]
        orders=list(itertools.permutations(modes))
        if j["order"]==2:
            orders.reverse()
        measurements=[[sample(k) for k in order] for order in orders]
    return dict(eligible=True,warmup=warm,measurements=measurements,fixture=ref["inputs"])


def combine(root):
    m=[receipt(root,f"meter-{order}") for order in (1,2)]
    observations={k:[] for k in price02.OPTIONS}
    digests={}
    for batch in m:
        check(len(batch["measurements"])==6,"all six orderings")
        for order in batch["measurements"]:
            for v in order:
                k=v["quota"]
                check(digests.setdefault(k,v["digest"])==v["digest"] and v["elapsed_s"]>0,
                      "independent repeat")
                observations[k].append(v["elapsed_s"])
    check(all(len(x)==12 for x in observations.values()),"same count")
    times=[statistics.median(v) for v in observations.values()]
    return dict(eligible=True,medians=times,surcharge=price02.penalty(times),costs=observations,
                measurement_s=sum(z["seconds"] for z in m),
                collection_s=receipt(root.parent/"isolate02","record")["seconds"])


def admit(root,j):
    a,c=j["needs"]
    x=run.match(root,a,root,c)
    if root.name=="repack02" or j["config"]=="equal":
        d=run.peer(root,receipt(root,"compile"))
        other="p1-priced" if root.name=="repack02" else "p1-paired"
        y=(run.match(root,a,d,other) if root.name=="repack02" else probes.unchanged(root,a,d,other))
        x.update(eligible=x["eligible"] and y["eligible"],same_rule=y)
    return x


def outcome(root,j):
    r=run.outcome(root,j)
    key=j["source"]
    actual=receipt(root,key)
    check(actual["allocation"]==sha(root/"runs"/key/"budget.json"),"ledger changed")
    if root.name=="repack02" or key=="equal":
        d=run.peer(root,receipt(root,"compile"))
        other="priced" if root.name=="repack02" else "paired"
        match=(run.match(root,key,d,other) if root.name=="repack02" else probes.unchanged(root,key,d,other))
        diff=[]
        for u in run.STEPS:
            a,c=run.raw(root,key,u),run.raw(d,other,u)
            check(a.keys()==c.keys(),"same panels")
            diff.extend((u,*z) for z in a if a[z]!=c[z])
        r.update(same_rule=match,panel_mismatches=diff,eligible=r["eligible"] and match["eligible"] and not diff)
    # Only the priced decision reads a cost. Other methods keep the system-wide validation
    # expense visible, but are not charged for an unused training dependency.
    priced=actual["job"]["mode"]=="priced"
    table=receipt(root,"cost") if priced else None
    acquisition=table["measurement_s"]+table["collection_s"]+table["fit_s"] if priced else None
    needed=acquisition if priced else 0.
    first=None if r["online_with_setup"] is None else r["online_with_setup"]+needed
    r.update(extra_substeps=actual["extra_steps"],quota_histogram=actual["quota_histogram"],
             calibration_s=needed,all_clock_work_s=acquisition,first_use_s=first,
             first_with_validation_s=None if first is None else first+r["validation_s"])
    return r


def measure(root,folder,j):
    k=j["kind"]
    if k=="kernel":
        d=root.parent/j["peer"]["batch"]
        check(iso.binding(d)==j["peer"]["plan"],"peer terminal")
        key="paired-report" if root.name=="price02" else "priced-report"
        if read(d/"lanes-complete.json")["states"][key]!="done":
            return dict(eligible=False,missing=key)
        return run.setup(root,folder,j)
    if k=="clock":
        return clock(root,folder,j)
    if k=="cost":
        tic=time.perf_counter()
        r=combine(root)
        return dict(**r,fit_s=time.perf_counter()-tic)
    if k=="reuse":
        d=run.peer(root,receipt(root,"compile"))
        src=receipt(d,"cost")
        return {k:src[k] for k in ("eligible","medians","surcharge","measurement_s","collection_s","fit_s")}
    if k in ("train","pilot"):
        cost=receipt(root,"cost")["surcharge"] if j["mode"]=="priced" else 0.
        with price02.Allocation(j["mode"],cost).install() as trial:
            r=run.train(root,folder,j)
        audit=trial.totals(j["updates"])
        write(folder/"budget.json",audit)
        check(audit["extra_substeps"]*128==r["requested_steps"],"auxiliary work")
        histogram={str(k):sum(z[1]==k for rows in audit["updates"].values() for z in rows)
                   for k in price02.OPTIONS}
        return dict(**r,allocation=sha(folder/"budget.json"),quota_histogram=histogram,
                    extra_steps=audit["extra_substeps"],probe_replays=audit["replays"])
    if k=="gate":
        return admit(root,j)
    if k=="judge":
        return run.measure(root,folder,j)
    if k=="outcome":
        r=outcome(root,j)
    else:
        check(k=="summary","unknown task")
        states={name:read(root/f"state/{name}.json")["state"] for name in j["after"]}
        completed={a:receipt(root,a+"-report") for a in SCHEDULES[root.name] if states[a+"-report"]=="done"}
        rows={a:{f:v[f] for f in ("n","retained","control","quota_histogram","high","work","wall_s",
                          "train_s","judge_s","online_with_setup","first_use_s","first_with_validation_s",
                          "calibration_s","all_clock_work_s","extra_substeps","solver_fallbacks","transfer")}
              for a,v in completed.items()}
        pairs={a+"-vs-"+c:run.paired(v,w) for a,v in completed.items()
               for c,w in completed.items() if a!=c}
        r=dict(eligible=len(completed)==len(SCHEDULES[root.name]),states=states,
               clock=receipt(root,"cost") if states["cost"]=="done" else None,
               methods=rows,comparisons=pairs,formal_speedup=None)
    write(folder/"comparison.json",r)
    return r
