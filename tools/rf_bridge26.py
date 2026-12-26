"""Drive private per-action masks, guarded CUDA, general replay and tiled PPO together."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import statistics
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import patch
from tools.rf_pool import check,sha,read,write
from tools import rf_engine26,rf_graph26
from tools.rf_route22 import STATE,MASK
from robofidelity import checked26,graph26

ROOT=Path(__file__).resolve().parents[1]
ENGINE="4049f1d94ef6e1fb4c1f6b4f951468a2af582b48416e487ff4aa84d4f5ee5758"
VALUE="bcc7b2f74a4494fdbb0538641581472194ad793a4a058579747e6fa2c3e4d3b2"
RULES=("low","periodic","random","physical","event","signed")


def jobs(root):
    base=root.parent
    check(sha(base/"engine26/plan.json")==ENGINE and sha(base/"value26/plan.json")==VALUE,"upstream")
    engine=read(base/"engine26/plan.json")
    fits={}
    for code in (4,10):
        f=base/f"value26/receipts/fit-64-{code}.json"
        check(read(f)["eligible"] and read(f)["plan"]==VALUE,"frozen fit")
        fits[code]=sha(f)
    d=dict(compile=dict(cpu=True,kind="compile",arch="sm_120"))
    for block in (1,2):
        for dt in ((2,10) if block==1 else (10,2)):
            k=f"a{block}-{dt}-16"
            d["repeat-"+k]=dict(engine["jobs"][k],kind="repair",original=k)
    for code in (4,10):
        d[f"guard-{code}"]=dict(kind="guard",dt=code/10,fit=fits[code],needs=["compile"])
    for b in (1,2):
        order=lambda x:x if b==1 else x[::-1]
        seeds=list(range(2660001+32*(b-1),2660025+32*(b-1)))
        tests=[("official",2),("high",2)]+[(rule,code) for code in (4,10) for rule in ("official",*RULES)]
        for method,code in order(tests):
            key=f"r{b}-{method}-{code}"
            lo=4 if code==2 else code
            d[key]=dict(kind="closed",block=b,method=method,dt=code/10,fit=fits[lo],
                seeds=seeds,steps=12,route="low_first",needs=[] if method=="official" else [f"guard-{lo}"])
        for rule,code in order([("high",2),("event",10),("signed",4)]):
            k=f"r{b}-{rule}-{code}"
            d[k+"-eight"]=dict(d[k],kind="identity",seeds=seeds[:8],needs=[k])
    return d


def build(folder,job):
    src=ROOT/"robofidelity/guard26.cu"
    lib=folder/"guarded.so"
    cmd=["nvcc","-std=c++17","-O3","-arch="+job["arch"],"--fmad=false","--shared",
         "-Xcompiler=-fPIC","--cudart=shared","-Xptxas=-v","-I"+str(src.parent),str(src),"-o",str(lib)]
    with (folder/"compiler.txt").open("xb") as log:
        subprocess.run(cmd,stdout=log,stderr=log,check=True)
    return dict(eligible=True,binary=sha(lib),source=sha(src),flags=cmd[1:-4],
                build=sha(folder/"compiler.txt"),nvcc=subprocess.check_output(["nvcc","--version"],text=True))


def library(root):
    f=root/"runs/compile/guarded.so"
    check(sha(f)==read(root/"receipts/compile.json")["binary"],"kernel changed")
    return f


def make(root,dest,job):
    import torch as t
    from tools import rf_wide as wide
    seeds=job["seeds"]
    dt=job["dt"]
    rule=job["method"]
    if rule=="official":
        return rf_graph26.make(dest,seeds,dt,"graph")
    low=.4 if dt==.2 else dt
    cfg=SimpleNamespace(device="cuda",seeds=list(seeds),slots=len(seeds),worlds=512,dt=.2,arm=rule,
                       tolerance=1e-8,integrator="euler",determinism="constraint",iterations=0,
                       soft_ms=0.,stack="4.2.0",allow_slow=False,nconmax=32,reverse_order=False)
    fit=None
    if rule=="signed":
        f=root.parent/f"value26/receipts/fit-64-{round(low*10)}.json"
        check(sha(f)==job["fit"] and read(f)["plan"]==VALUE,"frozen rule")
        fit={k:t.tensor(z,device="cuda",dtype=t.float64) for k,z in read(f)["model"].items()}
    dest.mkdir()
    old=wide.Plant
    with patch.object(wide,"Plant",lambda n,a,dev:old(128,a,dev)):
        p=wide.Pool(cfg,dest)
    p.body=checked26.attach(p,library(root),root.parent/"next22/a/step-cpu.npz",job["route"],rule,low,fit)
    graph26.install(p)
    for i in range(len(seeds)):
        p.fill(i)
    return p


def audit(root,folder,job):
    """Check independent hardware paths and replay both genuine and injected unsupported requests."""
    import torch as t
    import mujoco as mj
    import numpy as np
    from p08 import v3_solver_test as fx
    from tools.rf_route_mix22 import Bench,masks,signature,difference
    t.set_num_threads(1)
    src=root.parent/"next22/a/step-cpu.npz"
    history=root.parent/"route22/inputs/s1-both.bin"
    check(sha(src)==STATE and sha(history)==MASK,"fixture")
    n=4096
    lo=round(2/job["dt"])
    lib=library(root)
    b=Bench(lib,src,n)
    s=checked26.Solver(lib,src,n)
    cases={}
    for label,mask in masks(n,history.read_bytes()).items():
        req=t.where(t.from_numpy(mask).cuda(),10,lo).int()
        ref=b.run("original",req,10)
        results={}
        for mode in checked26.MODES:
            def evaluate():
                for x,z in zip(b.x,b.orig,strict=True):
                    x.copy_(z)
                z=s.run(mode,req,b.x,b.out[:3])
                return [v.clone() for v in [*b.x[:3],*b.out[:3],s.clear,s.it]],z.clone()
            out,flags=evaluate()
            repeat,again=evaluate()
            check(all(bool(t.isfinite(a).all()) for a in out),"nonfinite state")
            results[mode]=dict(first=difference(ref,out),repeat=difference(out,repeat),
                repeat_flags=t.equal(flags,again),ambiguous=int((flags!=0).sum()),
                hits={str(k):int(((flags&k)!=0).sum()) for k in (1,2,4,8)},
                flags=signature(flags),outputs=[signature(v) for v in out])
        cases[label]=results
    valid=all(not (x["first"] or x["repeat"]) and x["repeat_flags"]
              and x["flags"]==group["scalar"]["flags"] for group in cases.values() for x in group.values())
    special=dict(job,method="event",route="low_first",seeds=list(range(2669001,2669009)))
    p=make(root,folder/"challenge",special)
    a=p.sim
    # Original native model confirms the self-contact example independently, before the CUDA path.
    m,_=fx.fixture_data(ROOT/"assets/go2",mj)
    d=mj.MjData(m)
    d.qpos[:]=[0.,0.,.57,1.,0.,0.,0.,.55806471,2.16525698,-1.30642988,.603433,1.06889224,
        -1.00451782,-.49770947,3.39952264,-2.0188815,-.92852109,2.51288069,-1.67453565]
    mj.mj_forward(m,d)
    check(any(0 not in pair for pair in d.contact.geom),"self-contact fixture")
    contacts=d.contact.geom.tolist()
    a.q[[0,256]]=t.tensor(d.qpos,device=p.device,dtype=t.float32)
    # A slight shin contact. Deeper penetrations would overflow the general solver's capacity.
    d.qpos[:]=a.q0.cpu().numpy()
    d.qpos[2]=.265
    mj.mj_forward(m,d)
    feet={m.geom(k).id for k in ("FL","FR","RL","RR")}
    check(d.ncon<=32 and d.nefc<=160 and any(0 in pair and not feet.intersection(pair)
          for pair in d.contact.geom),"shin fixture")
    a.q[[1,257],2]=.265
    a.force_ids=[2,258]
    a.sub.copy_(t.where(t.arange(n,device=p.device)%512<128,10,lo).int())
    a.pre=a.sub.clone()
    x=t.zeros(n,12,device=p.device)
    bias=p.plan[:,6]
    down=p.plan[:,5]
    start={k:v.clone() for k,v in a.carry().items()}
    a.step(x,bias,down)
    flags=a.ledger[-1][1]
    matches=[]
    for pos in (0,1,2,256,257,258):
        g=a.general[int(a.sub[pos])]
        g.reset(t.ones(g.n,device=p.device,dtype=t.bool))
        for k,y in g.carry().items():
            y.copy_(start[k][pos].expand_as(y))
        g.step(x[pos].expand(g.n,-1),bias[pos].expand(g.n),down[pos].expand(g.n))
        expected=[v[0] for v in (g.q,g.v,g.warm,g.u,g.over)]+[v[:,0] for v in (g.xy,g.pos,g.trace)]
        actual=[v[pos] for v in (a.q,a.v,a.warm,a.u,a.over)]+[v[:,pos] for v in (a.xy,a.pos,a.trace)]
        fields=[t.equal(u.contiguous().reshape(-1).view(t.uint8),v.contiguous().reshape(-1).view(t.uint8))
                for u,v in zip(expected,actual,strict=True)]
        matches.append(dict(id=pos,flag=int(flags[pos]),exact=fields))
    valid=valid and all(v["flag"]&k and all(v["exact"]) for v,k in zip(matches,[1,8,16,1,8,16],strict=True))
    return dict(eligible=bool(valid),cases=cases,fallback=matches,contacts=contacts,shin=d.contact.geom.tolist(),
                scope="Foot-only reference, two self contacts, two low bodies and two forced replays. Not native equivalence everywhere.")


def closed(root,folder,job):
    import torch as t
    t.set_num_threads(1)
    tic=time.perf_counter()
    p=make(root,folder/"go2",job)
    init=p.sync()-tic
    rows=[]
    for u in range(1,job["steps"]+1):
        row=rf_graph26.update(p,range(p.s))
        if job["method"]!="official":
            z=p.sim.audit()
            for i,k in enumerate(job["seeds"]):
                row["identities"][str(k)].update(precision=z["request"][i],general=z["flags"][i])
            row["cost"]=z
        rows.append(row)
        print(u,job["method"],row["rollout_s"],row["learn_s"],row.get("cost",{}).get("general","native"),flush=True)
    elapsed=p.sync()-tic
    comp=None
    if job["kind"]=="identity":
        ref=read(root/"receipts"/(job["needs"][0]+".json"))
        a=[dict(identities={str(s):row["identities"][str(s)] for s in job["seeds"]}) for row in ref["trace"]]
        comp=rf_graph26.mismatch(a,rows)
    return dict(eligible=comp is None or comp["first"] is None,comparison=comp,trace=rows,
                init_s=init,inside_s=elapsed,decisions=job["steps"]*32*p.n,
                measured_s=sum(r["rollout_s"]+r["learn_s"] for r in rows),
                body=getattr(p,"body",None),warnings=sum(r["flags"] for r in rows),
                scope="Short PPO trajectories. Includes selection and replays. Modified physics requires independent validation.")


def measure(root,folder,job):
    kind=job["kind"]
    if kind=="compile":
        return build(folder,job)
    if kind=="guard":
        return audit(root,folder,job)
    if kind=="repair":
        end=read(root.parent/"engine26/lanes-complete.json")
        check(end["plan"]==ENGINE and end["states"][job["original"]]=="failed","not a missing task")
        return rf_graph26.adjoint(folder,job)
    return closed(root,folder,job)
