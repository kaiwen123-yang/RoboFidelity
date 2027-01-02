"""Strong, fixed development controls on the fresh Go2 cohort. No learned calibration."""
from __future__ import annotations

from unittest.mock import patch
import time

from robofidelity import router27
from tools import rf_online02 as exp, rf_budget27 as b, rf_origin29 as orig, rf_drift29 as drift
from tools.rf_drift29 import receipt
from tools.rf_pool import read,check,sha,write

ARMS=("rowcone","high","low","periodic","official42")


def design(block,ref):
    ids=exp.control.NEW[block]
    base=exp.control.source(block)
    jobs=dict(compile=dict(kind="kernel",cpu=True,reference=ref,cohort=block,parent=base,
                           hold=[f"../{base}/lanes-complete.json#plan","==",ref]))
    def spec(k,n):
        stock=k in ("rowcone","official42")
        return dict(kind="pilot" if n==12 else "train",python="py40" if k=="rowcone" else "py42",
                    updates=n,cohort=block,config=k,arm="stock" if stock else k,layout="direct",seeds=list(ids),
                    route="official" if stock else "seven-small",needs=["compile"])
    arms=ARMS if block==1 else ARMS[::-1]
    for i,modes in ((1,arms),(2,arms[::-1])):
        for k in modes:
            jobs[f"p{i}-{k}"]=spec(k,12)
    for k in arms:
        jobs["gate-"+k]=dict(kind="gate",cpu=True,needs=[f"p1-{k}",f"p2-{k}"])
    previous=[]
    for k in arms:
        r=spec(k,512)
        r["needs"].append("gate-"+k)
        r["after"]=previous
        jobs[k]=r
        exams=[]
        for u in exp.STEPS:
            label=f"{k}-u{u}"
            jobs[label]=dict(kind="judge",python="py40",source=k,cohort=block,step=u,needs=[k])
            exams.append(label)
        jobs[k+"-report"]=dict(kind="outcome",cpu=True,source=k,needs=[k,*exams])
        previous=[k+"-report"]
    jobs["report"]=dict(kind="summary",cpu=True,after=list(jobs))
    return jobs


def jobs(root):
    block={"fixed02":1,"fixedb02":2}[root.name]
    ref=root.parent/exp.control.source(block)
    h=sha(ref/"plan.json")
    check(h==read(ref/"registration.json")["plan"],"new inputs")
    replay=root.parent/"replay29"
    check(receipt(replay,"check-rowcone")["different"]==0 and exp.iso.binding(replay)==
          receipt(replay,"check-rowcone")["plan"],"fixed 4.0 repeatability")
    exp.control.v3.validate(root)
    return design(block,h)


def train(root,folder,j):
    import torch as t
    t.set_num_threads(1)
    epoch=time.time()
    tic=time.perf_counter()
    src=receipt(root,"compile")
    ids=j["seeds"]
    n=j["updates"]
    mode=j["config"]
    keep=exp.STEPS if n==512 else (n,)
    check(mode in ARMS and n in (12,512) and ids==list(exp.control.NEW[j["cohort"]]),"workload")
    path=folder/"workers"
    if j["arm"]=="stock":
        p=b.make(root,path,j,ids,route="stock",table=None)
    else:
        # Fixed uniform requests use the original high/low/periodic controls. No score table.
        def fixed(pool,backup,lib,source,route,rule,low_dt,fit,*,backend,profile,setting,models):
            check(rule==mode and low_dt==1. and fit is None and models is None,"fixed control")
            return router27.Router(pool,backup,lib,source,route,rule,low_dt,None,backend=backend,
                                   profile=profile,setting=setting)
        with patch.object(b.budget,"Demand",fixed):
            p=b.make(root,path,j,ids,route=j["route"],table=None)
    init=p.sync()-tic
    check([q["seed"] for q in p.slot]==ids,"initial seed roster")
    initial={str(s["seed"]):[s["init"],s["schedule"]] for s in p.slot}
    check(initial==src["initial"],"same schedule as the independent reference")
    snap={k:{} for k in initial}
    trace={k:[] for k in initial}
    phases=dict(rollout_s=0.,learn_s=0.,audit_s=0.)
    outputs={}
    costs=[]
    warn=0
    for u in range(1,n+1):
        warn+=b.relay.step(p,trace,costs,phases)
        if u in keep:
            for pos,s in enumerate(ids):
                k=str(s)
                meta=p.checkpoint(pos)
                check(len(meta["identity"])==7 and sha(path/k/meta["name"])==meta["sha256"]
                      and u==p.slot[pos]["update"],"checkpoint")
                snap[k][str(u)]=meta
                if u==n:
                    outputs[k]=dict(returned_s=p.sync()-tic,checkpoint=meta)
        if u%16==0 or u==n:
            print(mode,u,n,round(p.sync()-tic,2),warn,flush=True)
    inside=p.sync()-tic
    work=24*512*32*n
    high=0 if mode=="low" else work//4 if mode=="periodic" else work
    if j["arm"]=="stock":
        check(not costs,"stock route")
    else:
        check(len(costs)==n and sum(q["high"] for q in costs)==high and
              sum(q["attempts"] for q in costs)==100*high+20*(work-high),"actual substeps")
    write(folder/"trace.json",dict(trajectory=trace,costs=costs))
    digest=sha(folder/"trace.json")
    write(folder/"physics.json",dict(allocator=mode,route=j["route"],stack=j["python"],high_ms=.2,
          low_ms=None if j["arm"]=="stock" else 1.,feedback_ms=2,assignments=digest,
          snapshot_points=list(keep),fixed=True,tariff=False))
    result=dict(eligible=True,started_worker=epoch,inside_s=inside,work=work,decisions=work,high=high,
                initial=initial,initialized_s=init,trace=digest,physics=sha(folder/"physics.json"),snapshots=snap,
                outputs=outputs,checkpoints={s:{u:v["sha256"] for u,v in z.items()} for s,z in snap.items()},
                phases=phases,route=j["route"],layout="direct",warnings=warn,calibration={},
                replays=sum(a["general"] for a in costs),requested_steps=100*high+20*(work-high),
                peak_torch_bytes=t.cuda.max_memory_allocated(),train_s=time.perf_counter()-tic)
    if n==512:
        errors=[]
        for i in (1,2):
            k=f"p{i}-{mode}"
            old=b.relay.tracefile(root/"runs"/k,receipt(root,k))
            errors.append(b.relay.mismatch(old,{s:x[:12] for s,x in trace.items()}))
        result.update(exact_prefix=not any(errors),pilot_first=errors)
    return result


def measure(root,folder,j):
    k=j["kind"]
    if k in ("kernel","judge"):
        return exp.measure(root,folder,j)
    if k in ("pilot","train"):
        if j["config"]=="rowcone":
            with orig.corrections("110") as flags,drift.flags("40",2):
                r=train(root,folder,j)
            return dict(**r,corrections=flags)
        return train(root,folder,j)
    if k=="gate":
        a,c=j["needs"]
        return b.compare(root/"runs"/a,receipt(root,a),root/"runs"/c,receipt(root,c))
    if k=="outcome":
        result=exp.full.report(root,j)
        key=j["source"]
        tr=receipt(root,key)
        total=None if result["t6"] is None else result["t6"]+(tr["started_worker"]-tr["started"])
        counts={f:sum(r[f] for r in result["final"].values())
                for f in ("strict","fall","nonfinite","joint_limit","warnings")}
        validations=sum(receipt(root,k)["seconds"] for k in ("compile","p1-"+key,"p2-"+key,"gate-"+key))
        result.update(control=counts,online_with_setup=total,validation_s=validations,
                      with_validation_s=None if total is None else total+validations,formal_speedup=None)
    else:
        check(k=="summary","job")
        states={name:read(root/f"state/{name}.json")["state"] for name in j["after"]}
        rows={k:receipt(root,k+"-report") for k in ARMS if states[k+"-report"]=="done"}
        result=dict(eligible=len(rows)==len(ARMS),states=states,
                    controls={a:{k:v[k] for k in ("n","retained","control","train_s","wall_s","high","rate",
                              "online_with_setup","with_validation_s")} for a,v in rows.items()},
                    formal_speedup=None)
    write(folder/"comparison.json",result)
    return result
