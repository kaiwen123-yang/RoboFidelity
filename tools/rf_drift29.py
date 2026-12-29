"""Recover original summaries without changing frozen evidence. Isolate GPU repeatability."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json

from tools import rf_device28 as dev
from tools.rf_pool import check,read,sha,write

ROOT=Path(__file__).resolve().parents[1]
REPAIRS=("stack28","route28","layout28")
# 1 = order contacts, 2 = order constraints, 4 = reproducible floating reductions.
MODES={"base":("40",2),"sum":("40",6),"sort":("40",3),"all":("40",7),"new":("42",2)}


def prior(name):
    return read(ROOT/f"data/review28/{name}.json")["plan"]


def design():
    plan={}
    for name in REPAIRS:
        plan["repair-"+name]=dict(kind="repair",cpu=True,source=name,expected=prior(name))
    plan["compile"]=dict(kind="source",cpu=True,after=list(plan))
    for repeat in range(1,4):
        order=list(MODES)
        if repeat==2:
            order.reverse()
        for method in order:
            version,flags=MODES[method]
            spec=dict(method=method,version=version,bits=flags,repeat=repeat,python="py"+version)
            plan[f"trace-{method}-{repeat}"]=dict(kind="trace",**spec,after=["compile"])
    for method in MODES:
        plan["compare-"+method]=dict(kind="compare",cpu=True,method=method,
            needs=[f"trace-{method}-{i}" for i in range(1,4)])
    for i in (1,2):
        for method in (("base","sum","sort","all","new") if i==1 else ("new","all","sort","sum","base")):
            version,flags=MODES[method]
            plan[f"p{i}-{method}"]=dict(kind="pilot",method=method,version=version,bits=flags,python="py"+version,
                config=method,rule="high",path="stock"+version,layout="direct",updates=12,
                seeds=list(dev.IDS),needs=["compile"])
    for method in MODES:
        plan["gate-"+method]=dict(kind="gate",method=method,cpu=True,
           needs=["compare-"+method,f"p1-{method}",f"p2-{method}"])
    plan["report"]=dict(kind="summary",cpu=True,after=list(plan))
    return plan


def jobs(root):
    dev.full.jobs(root)
    for name in REPAIRS:
        check(sha(root.parent/name/"plan.json")==prior(name),"original "+name)
    return design()


def repair(root,folder,j):
    from tools import rf_wide_eval
    src=root.parent/j["source"]
    plan=read(src/"plan.json")
    end=read(src/"lanes-complete.json")
    check(sha(src/"plan.json")==end["plan"]==j["expected"]==prior(src.name),"source")
    check(end["states"]["report"]=="failed" and
          (src/"logs/report.log").read_text().strip().endswith("NameError: name 'ROOT' is not defined"),"unexpected failure")
    check(sha(src/"repo/data/review28/delivery.json")==sha(dev.ROOT/"data/review28/delivery.json"),"baseline")
    ledger=read(src/"upload/verified.json")
    check(ledger["plan"]==j["expected"] and sha(src/"upload/members.json")==ledger["members"],"release")
    members=read(src/"upload/members.json")
    def verified(path):
        check(sha(src/path)==members[path]["sha256"],path)
        return read(src/path)
    for k,state in end["states"].items():
        check(read(src/f"state/{k}.json")["state"]==state,"old state")
        if state not in ("done","negative"):
            continue
        r=verified(f"receipts/{k}.json")
        check(r["eligible"]==(state=="done") and r["job"]==plan["jobs"][k] and
              r["plan"]==j["expected"] and r["id"]==k,"old receipt")
        if r["job"]["kind"]=="judge":
            raw=verified(f"runs/{k}/scores-rows.json")
            check(r["raw"]==sha(src/f"runs/{k}/scores-rows.json") and len(raw["rows"])==72 and
                  rf_wide_eval.reduce(raw)==r["rows"],"scene outcomes")
        if r["job"]["kind"]=="outcome":
            outcome=json.loads(json.dumps(dev.full.report(src,r["job"])))
            check(all(r[q]==v for q,v in outcome.items()),"delivery")
    result=dev.aggregate(src,plan["jobs"]["report"])
    write(folder/"comparison.json",result)
    check(set(result["measured"])=={k for k in dev.LONG[src.name] if end["states"][k+"-report"]=="done"},"arms")
    return dict(eligible=True,source_plan=j["expected"],source_complete=result["eligible"],
                observed=list(result["measured"]),old_failure=sha(src/"logs/report.log"),
                comparison=sha(folder/"comparison.json"),formal_speedup=None)


@contextmanager
def flags(version,bits):
    import mujoco_warp as mw
    from tools import rf_wide as wide
    old=wide.Plant.__init__
    mode=mw.DeterminismType(bits)
    def plant(obj,n,a,device):
        a.stack="4.0.0" if version=="40" else "4.2.0"
        a.allow_slow=version=="40"
        a.determinism="rf_selected"
        # Expose the composite flag solely to the old string-based constructor.
        with patch.object(mw,"DeterminismType",SimpleNamespace(RF_SELECTED=mode)):
            old(obj,n,a,device)
        check(int(obj.model.opt.deterministic)==bits,"solver flags")
    with patch.object(wide.Plant,"__init__",plant):
        yield


def sig(*args):
    return dev.twin.signature(dict(enumerate(args)))


def trace(root,folder,j):
    import torch as t
    t.set_num_threads(1)
    with flags(j["version"],j["bits"]):
        p=dev.b.make(root,folder/"input",dict(arm="stock"),dev.IDS,route="stock",table=None)
    s=p.sim
    before=dev.bank_state(p)
    frames=[]
    step=s.step
    def record(a,bias,down):
        incoming=dev.twin.signature(dict(**s.carry(),action=a,bias=bias,down=down))
        step(a,bias,down)
        z={k:sig(getattr(s,k)) for k in ("q","v","warm","u","xy","pos","trace","over")}
        frames.append(dict(input=incoming,**z))
        if len(frames)==1:
            import numpy as np
            np.savez_compressed(folder/"first.npz",**{k:getattr(s,k).detach().cpu().numpy()
                                for k in ("q","v","warm","u","trace")})
    with patch.object(s,"step",record):
        batch=p.rollout()
    check(len(frames)==32 and not bool(p.hard),"physical rollout")
    tensors=[sig(v) for v in batch]
    rng=sig(*(g.get_state() for g in p.gen))
    result=p.learn(batch)
    check(all(bool(t.isfinite(x).all()) for x in result) and bool((p.bank.step==32).all()),"update")
    return dict(eligible=True,initial=before,frames=frames,rng=rng,tensors=tensors,post=dev.bank_state(p),
                first_file=sha(folder/"first.npz"),fast=bool(s.fast),actual_bits=int(s.model.opt.deterministic))


def receipt(root,k):
    r=read(root/f"receipts/{k}.json")
    check(r["id"]==k and r["plan"]==sha(root/"plan.json") and r["eligible"],"bound "+k)
    return r


def differences(a,b):
    check((a["initial"],a["frames"][0]["input"],a["rng"],a["actual_bits"])==
          (b["initial"],b["frames"][0]["input"],b["rng"],b["actual_bits"]),"changed inputs")
    diff=[dict(tick=i,fields=sorted(k for k in x if y[k]!=x[k]))
          for i,(x,y) in enumerate(zip(a["frames"],b["frames"],strict=True)) if x!=y]
    return dict(first=diff[0] if diff else None,changed_ticks=len(diff),
                tensors=[i for i,(x,y) in enumerate(zip(a["tensors"],b["tensors"],strict=True)) if x!=y],
                updated=a["post"]!=b["post"])


def compare(root,j):
    import numpy as np
    group=[receipt(root,k) for k in j["needs"]]
    def load(r):
        f=root/"runs"/r["id"]/"first.npz"
        check(sha(f)==r["first_file"],"frame")
        with np.load(f,allow_pickle=False) as a:
            return {k:a[k] for k in a.files}
    a=load(group[0])
    results=[]
    for r in group[1:]:
        diff=differences(group[0],r)
        b=load(r)
        diff["action0"]={k:dict(max_abs=float(np.max(np.abs(x-b[k]))),
            worlds=int(np.any(x!=b[k],axis=(0,2) if k=="trace" else 1).sum())) for k,x in a.items()}
        results.append(diff)
    return dict(eligible=True,comparisons=results,stable=not any(
        x["changed_ticks"] or x["tensors"] or x["updated"] for x in results))


def measure(root,folder,job):
    kind=job["kind"]
    if kind=="repair":
        return repair(root,folder,job)
    if kind=="source":
        return dev.measure(root,folder,job)
    if kind=="trace":
        return trace(root,folder,job)
    if kind=="compare":
        return compare(root,job)
    if kind=="pilot":
        with flags(job["version"],job["bits"]):
            return dev.b.train(root,folder,dict(job,arm="stock"),layout="direct",route=job["path"],table=None)
    if kind=="gate":
        name,x,y=job["needs"]
        short=receipt(root,name)
        result=dev.b.compare(root/"runs"/x,receipt(root,x),root/"runs"/y,receipt(root,y))
        return dict(eligible=True,stable=short["stable"] and result["eligible"],one=short["stable"],twelve=result)
    check(kind=="summary","kind")
    states={k:read(root/f"state/{k}.json")["state"] for k in job["after"]}
    gates={m:receipt(root,"gate-"+m) for m in MODES if states["gate-"+m]=="done"}
    result=dict(eligible=all(v=="done" for v in states.values()),states=states,
                stable={k:v["stable"] for k,v in gates.items()},formal_speedup=None)
    write(folder/"comparison.json",result)
    return result
