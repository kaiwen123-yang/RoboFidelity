"""Guard dispatch in the original checked solver. Exact masks first, then balanced end-to-end pilots."""
from __future__ import annotations

import ctypes as ct
from pathlib import Path
import statistics

from robofidelity import packed02 as grid, residual26, router27, budget27
from tools import rf_online02 as run, rf_bridge26 as bridge
from tools.rf_pool import read, write, sha, check
from tools.rf_drift29 import receipt
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
SIZES=(4096,8192,12288)
MODES=("original","compact","reuse")
INTERVALS=(32,8)
BINARY_INPUT="853e981fb918986b8d88439b06cd7e0bdd9a1b1eb4e253060cd3a312cbcacee1"
MIN_SAVING=.01


def design(reference,prior,peers):
    jobs=dict(build=dict(kind="build",cpu=True),
              compile=dict(kind="kernel",cpu=True,cohort=1,parent="roster02",reference=reference,
                           hold=["../roster02/lanes-complete.json#plan","==",reference],
                           fixture=prior,peers=peers))
    checks=[]
    for n in SIZES:
        key=f"verify-{n}"
        jobs[key]=dict(kind="verify",python="py42",n=n,needs=["build","compile"])
        checks.append(key)
    for block in (1,2):
        for h in (INTERVALS if block==1 else INTERVALS[::-1]):
            for mode in (MODES if block==1 else MODES[::-1]):
                k=f"p{block}-{mode}-{h}"
                jobs[k]=dict(kind="pilot",python="py42",arm="priced",config=mode,mode=mode,
                             interval=h,rule="signed",layout="direct",updates=12,cohort=1,
                             route="seven-small",seeds=list(run.control.NEW[1]),needs=checks)
    for h in INTERVALS:
        keys=[f"p{i}-{mode}-{h}" for mode in MODES for i in (1,2)]
        jobs[f"gate-{h}"]=dict(kind="gate",cpu=True,interval=h,needs=keys)
    for h in INTERVALS:
        k=f"selected{h}"
        jobs[k]=dict(kind="train",arm="priced",config=k,python="py42",interval=h,rule="signed",
                     layout="direct",updates=512,cohort=1,route="seven-small",seeds=list(run.control.NEW[1]),
                     needs=[f"gate-{h}"],after=[] if h==32 else ["selected32-report"])
        keys=[]
        for u in run.STEPS:
            key=f"{k}-u{u}"
            jobs[key]=dict(kind="judge",python="py40",source=k,step=u,cohort=1,needs=[k])
            keys.append(key)
        jobs[k+"-report"]=dict(kind="outcome",cpu=True,interval=h,source=k,needs=[k,*keys])
    jobs["report"]=dict(kind="summary",after=list(jobs),cpu=True)
    return jobs


def jobs(root):
    def stamp(name):
        base=root.parent/name
        value=sha(base/"plan.json")
        check(value==read(base/"registration.json")["plan"],"registration")
        return value
    iso=root.parent/"isolate02"
    check(receipt(iso,"record")["inputs"]==sha(iso/"runs/record/inputs.npz")==BINARY_INPUT,
          "original 32-action inputs")
    peers={}
    for h,name in ((32,"arena02"),(8,"tempo02")):
        for k in ("robofidelity/roll02.py","robofidelity/credit02.py","tools/rf_online02.py"):
            check(sha(ROOT/k)==sha(root.parent/name/"repo"/k),"paired algorithm")
        peers[str(h)]=dict(batch=name,plan=stamp(name))
    return design(stamp("roster02"),stamp("isolate02"),peers)


def binary(root):
    lib=root/"runs/build/grid02.so"
    check(sha(lib)==receipt(root,"build")["binary"],"new guard binary")
    return lib


def verify(root,j):
    """Inspect recorded valid poses, and force a last-substep collision on both precision levels."""
    import numpy as np
    import torch as t
    from tools.rf_route_mix22 import stream
    t.set_num_threads(1)
    n=j["n"]
    directory=root.parent/"isolate02"
    fixture=directory/"runs/record/inputs.npz"
    check(run.iso.binding(directory)==receipt(root,"compile")["job"]["fixture"]
          and sha(fixture)==BINARY_INPUT and n in SIZES,"fixed input bank")
    expected=receipt(directory,"record")["frames"]
    new=grid.interface(binary(root))
    with patch.dict(residual26.CASES,{"seven":router27.NUMERICS["seven"]}):
        solver=residual26.Extended(bridge.library(root),root.parent/"next22/a/step-cpu.npz",n,"seven")
    solver.private_order=budget27.private_order
    feedback=[t.empty((10,n,k),device="cuda",dtype=t.float32) for k in (2,2,4)]
    active=0
    both_count=0
    records=[]
    injected=[]
    with np.load(fixture,allow_pickle=False) as bank:
        for i in range(32):
            def get(k):
                return t.from_numpy(bank[f"{i}-{k}"][:n].copy()).cuda()
            sub=get("sub")
            check(grid.eligible_order(t,sub),"128 high in every learner")
            order=budget27.private_order(sub)
            check(t.equal(order.sort().values,t.arange(n,device="cuda",dtype=t.int32))
                  and bool((sub[order[:n//4]]==10).all()),"exact partition")
            u=get("u")
            action=get("action")
            # The solver needs this tick's goal, not the previous control stored in the carry.
            from p08 import v3_solver_test as fx
            import mujoco as mj
            if i==0:
                m,_=fx.fixture_data(ROOT/"assets/go2",mj)
                with np.load(ROOT/"assets/go2"/fx.TRAJECTORY,allow_pickle=False) as f:
                    neutral=t.as_tensor(f["control"][0,8:20].astype("f4"),device="cuda")
                lo,hi=t.as_tensor(m.actuator_ctrlrange.T.copy(),dtype=t.float32,device="cuda")
                scale=t.tensor([.18,.32,.4]*4,device="cuda")
            goal=neutral+scale*action
            goal[:,::3]+=get("bias")[:,None]
            u.copy_(goal.clamp(lo,hi))
            x=[get("q"),get("v"),get("warm"),u,get("down").contiguous()]
            flags=solver.run("low_first",sub,x,feedback).clone()
            check(bool((solver.it>=0).all()),"no invalid Newton output in the actual fixture")
            active+=int((flags!=0).sum())
            flags_a=t.zeros_like(flags)
            flags_b=t.zeros_like(flags)
            flags_c=t.zeros_like(flags)
            def call(target,packed):
                ptr=ct.c_void_p
                args=(solver.model,n,packed,ptr(order.data_ptr()),ptr(sub.data_ptr()),ptr(solver.tape.data_ptr()),
                      ptr(solver.it.data_ptr()),ptr(target.data_ptr()),stream())
                check(new(*args)==0,"guard launch")
            def original(target):
                # The original mode 5 only dereferences the fields used by the guard grid.
                ptr=ct.c_void_p
                code=solver.lib.rf_checked26(solver.model,n,5,ptr(order.data_ptr()),ptr(sub.data_ptr()),
                         *[ptr(v.data_ptr()) for v in (*x,*feedback,solver.clear,solver.it,solver.tape,target)],stream())
                check(code==0,"reference launch")
            original(flags_a)
            call(flags_b,0)
            call(flags_c,1)
            check(t.equal(flags_a,flags_b) and t.equal(flags_a,flags_c),"changed guard flags")
            both_count+=int((flags_a!=0).sum())
            if n==12288:
                from tools.rf_isolate02 import digest
                check(digest([flags])==expected[i]["mask"],"original replay mask")
            events=[]
            for mode in ((0,1,1,0) if i%2==0 else (1,0,0,1)):
                a,b=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(5):
                    call(flags_b if mode==0 else flags_c,mode)
                b.record()
                events.append((mode,a,b))
            t.cuda.synchronize()
            measures=[[m,a.elapsed_time(b)/5] for m,a,b in events]
            records.append(dict(tick=i,measures_ms=measures,actual=int((flags!=0).sum()),
                                guard_hits=int((flags_a!=0).sum())))
            if i in (0,31):
                # The known self-contact geometry in bridge26. Isolate guards from the solver.
                pose=t.tensor([.55806471,2.16525698,-1.30642988,.603433,1.06889224,-1.00451782,
                               -.49770947,3.39952264,-2.0188815,-.92852109,2.51288069,-1.67453565],
                              device="cuda",dtype=t.float32)
                # Poison two known valid poses and one unused padding slot. The latter must be ignored.
                fine=int(order[0])
                coarse=int(order[-1])
                pad=int(order[-2])
                solver.tape[99,:,fine]=pose
                solver.tape[19,:,coarse]=pose
                solver.tape[99,:,pad]=float("nan")
                before=flags_a[pad].clone()
                flags_a.zero_()
                flags_c.zero_()
                original(flags_a)
                call(flags_c,1)
                check(t.equal(flags_a,flags_c) and int(flags_a[fine])&1 and int(flags_a[coarse])&1
                      and int(flags_a[pad])==int(before),"last substep and inactive padding")
                injected.append(dict(tick=i,fine=fine,coarse=coarse,padding=pad))
    return dict(eligible=True,real_flags=active,guard_hits=both_count,probes=injected,measurements=records,
                launches_original=n*100,launches_compact=n*40,unit="scheduled warps per action",
                median_ms={str(m):statistics.median(t for v in records for k,t in v["measures_ms"] if k==m)
                           for m in (0,1)})


def select(times,valid):
    """Compare like blocks. Require net benefit in each order including the measured rank overhead."""
    candidates=[m for m in MODES[1:] if valid[m] and all(x<y*(1.-MIN_SAVING)
                for x,y in zip(times[m],times["original"],strict=True))]
    return min(candidates,key=lambda m:sum(times[m])) if candidates else None


def peer(root,h):
    entry=receipt(root,"compile")["job"]["peers"][str(h)]
    d=root.parent/entry["batch"]
    check(run.iso.binding(d)==entry["plan"],"paired batch")
    return d


def gate(root,h):
    d=peer(root,h)
    times={}
    checks={}
    valid={}
    for mode in MODES:
        keys=[f"p{i}-{mode}-{h}" for i in (1,2)]
        times[mode]=[receipt(root,k)["inside_s"]-receipt(root,k)["initialized_s"] for k in keys]
        checks[mode]=[run.match(root,k,d,"p1-signed") for k in keys]
        valid[mode]=all(x["eligible"] for x in checks[mode])
    chosen=select(times,valid) if valid["original"] else None
    return dict(eligible=chosen is not None,selected=chosen,checks=checks,warm_s=times,valid=valid)


def measure(root,folder,job):
    k=job["kind"]
    if k=="build":
        return grid.build(folder)
    if k=="kernel":
        return run.setup(root,folder,job)
    if k=="verify":
        return verify(root,job)
    if k in ("pilot","train"):
        mode=job["mode"] if k=="pilot" else receipt(root,job["needs"][0])["selected"]
        hook=None
        counts=[]
        if mode!="original":
            check(mode in MODES,"admitted mode")
            lib=binary(root)
            def hook(sim):
                grid.bind(sim,lib,mode=="reuse")
                counts.append(sim.grid_counts)
        # The shared training check loads p1-<config> and p2-<config>. Use the actual
        # selected pilot names while keeping the frozen output/job id intact.
        key=f"{mode}-{job['interval']}"
        r=run.train(root,folder,dict(job,config=key),hook)
        if counts:
            check(sum(v["used"] for v in counts)==32*job["updates"] and not any(
                  v["original"] for v in counts),"not using the full 128/512 grid")
        return dict(**r,mode=mode,grid=counts)
    if k=="gate":
        return gate(root,job["interval"])
    if k=="judge":
        return run.measure(root,folder,job)
    if k=="outcome":
        h=job["interval"]
        d=peer(root,h)
        name=job["source"]
        tr=receipt(root,name)
        result=run.full.report(root,job)
        compare=run.match(root,name,d,"signed")
        changes=[]
        for u in run.STEPS:
            a,c=run.raw(root,name,u),run.raw(d,"signed",u)
            check(a.keys()==c.keys(),"panel IDs")
            changes.extend([u,*s] for s in a if a[s]!=c[s])
        result.update(eligible=result["eligible"] and compare["eligible"] and not changes,
                      same_algorithm=compare,changes=changes,selected=tr["mode"],
                      compile_s=receipt(root,"build")["seconds"],reference_s=receipt(d,"signed")["train_s"],
                      formal_speedup=None)
    else:
        check(k=="summary","invalid job")
        states={key:read(root/f"state/{key}.json")["state"] for key in job["after"]}
        result=dict(eligible=all(states[key]=="done" for key in states if key.startswith(("verify-","p1-","p2-"))),
                    states=states,gates={key:read(root/f"receipts/{key}.json") for key,v in states.items()
                                         if key.startswith("gate-") and v in ("done","negative")},
                    formal_speedup=None)
    write(folder/"comparison.json",result)
    return result
