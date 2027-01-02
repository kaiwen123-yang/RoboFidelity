"""Remove unused calibration from a fixed selector, then change only the execution layout."""
from __future__ import annotations
from unittest.mock import patch
from pathlib import Path
import time

from tools import rf_budget27 as b, rf_full27 as full, rf_isolate02 as iso
from tools.rf_pool import check, read, sha, write
from tools.rf_drift29 import receipt
from tools.rf_reconcile26 import STEPS
from tools.rf_long26 import normalized
from robofidelity.direct02 import Direct

ROOT=Path(__file__).resolve().parents[1]
NAMES=("direct","waves","dynamic")


def design(anchor):
    jobs={"compile":dict(kind="kernel",cpu=True,anchor=anchor)}
    def spec(k,n):
        return dict(kind="pilot" if n==12 else "train",seeds=list(b.relay.IDS),
                    python="py42",arm="priced",layout=k,updates=n,route="seven-small",
                    method="signal",calibration="none",needs=["compile"])
    for i,order in enumerate((NAMES,NAMES[::-1]),1):
        for k in order:
            jobs[f"p{i}-{k}"]=spec(k,12)
    for k in NAMES:
        jobs["gate-"+k]=dict(kind="gate",cpu=True,layout=k,needs=[f"p1-{k}",f"p2-{k}"])
    previous=[]
    for k in NAMES:
        job=spec(k,512)
        job["needs"].append("gate-"+k)
        job["after"]=previous
        jobs[k]=job
        keys=[]
        for u in STEPS:
            key=f"{k}-u{u}"
            jobs[key]=dict(kind="judge",python="py40",source=k,step=u,needs=[k])
            keys.append(key)
        jobs[k+"-report"]=dict(kind="outcome",cpu=True,source=k,needs=[k,*keys])
        previous=[k+"-report"]
    jobs["report"]=dict(kind="summary",cpu=True,after=list(jobs))
    return jobs


def jobs(root):
    return design(iso.jobs(root)["record"]["reference"])


def compare(root,key,old,name):
    return b.compare(root/"runs"/key,receipt(root,key),old/"runs"/name,receipt(old,name))


def gate(root,j):
    a,c=j["needs"]
    old = root.parent/"anchor30"
    x=compare(root,a,root,c)
    y=compare(root,a,old,"p1-signal")
    return dict(eligible=x["eligible"] and y["eligible"],repeated=x,unchanged=y)


def train(root,folder,j):
    setup=time.perf_counter()
    src=receipt(root,"compile")
    check(src["binary"]==sha(root/"runs/compile/guarded.so") and not src["tariff"],"kernel")
    check(j["route"]==src["route"] and j["calibration"]=="none","no pricing")
    # The frozen worker calls its router constructor 'priced'. No table or score model is passed.
    with patch.object(b.budget,"Demand",Direct):
        r=b.train(root,folder,j,layout=j["layout"],route=j["route"],table=None)
    check(r["high"]*4==r["work"] and r["requested_steps"]==r["work"]*40,"same logical work")
    meta=read(folder/"physics.json")
    meta.update(allocator="signal",renewal_actions=32,tariff=False,quota=128,iteration_limit=30,
                tolerance=[1e-7,1e-7],kernel=r["route"],algorithm="direct02")
    write(folder/"physics.json",meta)
    r.update(physics=sha(folder/"physics.json"),calibration={},first_use_reference_s=0.,
             worker_and_validation_s=time.perf_counter()-setup)
    if j["kind"]=="train":
        traces=read(folder/"trace.json")["trajectory"]
        early={k:v[:12] for k,v in traces.items()}
        diff=[]
        for i in (1,2):
            key=f"p{i}-"+j["layout"]
            diff.append(b.relay.mismatch(b.relay.tracefile(root/"runs"/key,receipt(root,key)),early))
        r.update(exact_prefix=not any(diff),pilot_first=diff)
    return r


def outcome(root,j):
    key=j["source"]
    r=full.report(root,j)
    actual=receipt(root,key)
    reference=root.parent/"anchor30"
    ref=receipt(reference,"signal")
    match=compare(root,key,reference,"signal")
    mismatches=[]
    for u in STEPS:
        def raw(d,k):
            name=f"{k}-u{u}"
            f=d/"runs"/name/"scores-rows.json"
            check(sha(f)==receipt(d,name)["raw"],"evaluation binding")
            return {(row["seed"],row["panel"]):normalized(row) for row in read(f)["rows"]}
        a,c=raw(root,key),raw(reference,"signal")
        check(len(a)==72 and a.keys()==c.keys(),"case alignment")
        mismatches.extend((u,*z) for z in a if a[z]!=c[z])
    check(actual["high"]==ref["high"],"same fine count")
    ok=r["eligible"] and match["eligible"] and not mismatches
    setup=actual["started_worker"]-actual["started"]
    total=None if r["t6"] is None else r["t6"]+setup
    # Keep verification work visible. A deployment can cache the binary and the pilots.
    pilots=sum(receipt(root,k)["seconds"] for k in ("compile","p1-"+key,"p2-"+key,"gate-"+key))
    counts={f:sum(row[f] for row in r["final"].values())
            for f in ("strict","fall","joint_limit","nonfinite","warnings")}
    r.update(eligible=ok,control=counts,identity_match=match,panel_differences=mismatches,
             reference="anchor30/signal",online_with_setup=total,first_use_reference_s=0.,
             pilot_and_build_s=pilots,with_validation_s=None if total is None else total+pilots,
             selector_s=actual["selector_ms"]/1000,peak_bytes=actual["peak_torch_bytes"],
             transfer=actual["transfer"],formal_speedup=None)
    return r


def measure(root,folder,job):
    kind=job["kind"]
    if kind=="kernel":
        check(iso.binding(root.parent/"anchor30")==job["anchor"],"reference")
        return iso.kernel(root,folder)
    if kind in ("pilot","train"):
        return train(root,folder,job)
    if kind=="gate":
        return gate(root,job)
    if kind=="judge":
        return full.judge(root,folder,job)
    if kind=="outcome":
        r=outcome(root,job)
    else:
        check(kind=="summary","task")
        states={k:read(root/f"state/{k}.json")["state"] for k in job["after"]}
        values={k:receipt(root,k+"-report") for k in NAMES if states[k+"-report"]=="done"}
        times={k:{a:v[a] for a in ("train_s","wall_s","online_with_setup","with_validation_s",
                                   "selector_s","n","retained","control","transfer")}
               for k,v in values.items()}
        r=dict(eligible=len(times)==3,states=states,methods=times,formal_speedup=None,
               note="24 development identities. Compare dynamic to waves at 16 slots and to direct at 24.")
    write(folder/"comparison.json",r)
    return r
