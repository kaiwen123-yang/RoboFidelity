"""Full native G1 and Franka PPO. Same decisions and rewards, no separate calibration run."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import json
import time

from robofidelity import credit02 as model
from tools import rf_trigger27 as old, rf_review27 as stats
from tools.rf_pool import check,read,sha,write
from tools.rf_drift29 import receipt

ROBOTS = ("g1","panda")
SEEDS = tuple(range(2739101,2739125))
SCENES = (2739501,2739502,2739601,2739602)
MODES = (*model.ARMS,"fixed1","fixed2")
AFTER = "trigger27"
ORIGIN = "dc4a1c75169043295f6492e0328290b8bde4fa4adf62bee323cbe13887c00493"
POINTS = (64,256,448,512)
ROOT = Path(__file__).resolve().parents[1]


def design():
    def job(kind,robot,**kw):
        return dict(cpu=True,python="py42",kind=kind,robot=robot,**kw)
    jobs={}
    for r in ROBOTS:
        jobs["check-"+r]=job("check",r,seed=SEEDS[0]-1,updates=6,
                              hold=[f"../{AFTER}/lanes-complete.json#plan","==",ORIGIN])
        jobs["control-"+r]=job("control",r,needs=["check-"+r],panels=list(SCENES))
    for block in range(2):
        for i,s in enumerate(SEEDS[12*block:12*(block+1)]):
            order=MODES[i%len(MODES):]+MODES[:i%len(MODES)]
            if block:
                order=order[::-1]
            for k in order:
                for r in ROBOTS:
                    name=f"train-{r}-{s}-{k}"
                    jobs[name]=job("train",r,arm=k,seed=s,updates=512,points=list(POINTS),
                                   panels=list(SCENES),needs=["check-"+r])
            for r in ROBOTS:
                jobs[f"pair-{r}-{s}"]=job("pair",r,seed=s,needs=[f"train-{r}-{s}-{k}" for k in MODES])
        for r in ROBOTS:
            ids=SEEDS[12*block:12*(block+1)]
            jobs[f"summary-{r}-{block}"]=job("summary",r,seeds=list(ids),
                  after=[f"pair-{r}-{s}" for s in ids]+["control-"+r])
    jobs["report"]=job("report","both",after=list(jobs))
    return jobs


def jobs(root):
    p=root.parent/AFTER
    check(sha(p/"plan.json")==read(p/"lanes-complete.json")["plan"]==ORIGIN,"native source")
    for f in ("robofidelity/cross22.py","robofidelity/platform26.py","robofidelity/transfer27.py",
              "robofidelity/trigger27.py","tools/rf_trigger27.py"):
        check(sha(ROOT/f)==sha(p/"repo"/f),"frozen task "+f)
    return design()


def replay_masks(n,d,s,robot,arm,signals,moments):
    """Replay the choices in their forward order. No later update is available to a decision."""
    import numpy as np
    state=model.Credit(16,4,d)
    check(signals.shape==(n,4,16) and moments.shape==(n,4,d),"replay shape")
    masks=[]
    for u in range(n):
        for tick in range(4):
            row=state.decide(signals[u,tick],model.key(robot,s,u,tick),arm)
            masks.append(np.packbits(row.mask,bitorder="little").tobytes()*8)
        state.commit(moments[u])
    return b"".join(masks),state.state()


def run(lib,folder,robot,seed,arm,n):
    import numpy as np
    t=lib.t
    fixed=arm.startswith("fixed")
    ms=int(arm[-1]) if fixed else 1
    env=lib.Native(robot,16,ms)
    pool=lib.Cohort(env,1,16,"cpu")
    l=pool.admit(0,seed)
    d=env.m.nu
    credit=model.Credit(16,4,d)
    pending=[]
    signals=[]
    moments=[]
    history=[]
    selected=0
    extra=0.
    learn=l.learn

    def choose(method,r,s,u,tick,obs,raw,fit):
        nonlocal selected
        check((r,s,u)==(robot,seed,credit.updates) and tick==len(pending)*8, "private schedule")
        x=old.policy.boundary(r,obs.detach().double().numpy())
        choice=credit.decide(x,model.key(r,s,u,tick//8),arm)
        signals.append(x)
        pending.append(choice)
        selected+=int(choice.used_estimate)
        return choice.mask

    def finish():
        nonlocal extra
        start=time.perf_counter()
        check(len(l.window)==32 and len(pending)==4,"rollout boundaries")
        with t.no_grad():
            obs,raw,_,v,r,done,term,boot=map(t.stack,zip(*l.window,strict=True))
            # Recover standardized Gaussian scores under the frozen actor. No additional sampling.
            eps=(raw-l.actor(obs))/.4
            labels=[]
            for i,p in enumerate(pending):
                ix=slice(i*8,(i+1)*8)
                labels.append((p,model.contribution(eps[ix],v[ix],r[ix],term[ix],done[ix],boot[ix])))
            moments.append(credit.observe(labels))
            pending.clear()
        extra+=time.perf_counter()-start
        return learn()

    snapshots={}
    common=[]
    folder.mkdir(exist_ok=True)
    start=time.perf_counter()
    with ExitStack() as stack:
        if not fixed:
            stack.enter_context(patch.object(old.policy,"choose",choose))
            stack.enter_context(patch.object(l,"learn",finish))
            work=stack.enter_context(old.policy.dispatch(lib,l,"coins",{}))
        else:
            work=dict(actions=n*32*16,fine=n*32*16 if ms==1 else 0,steps=n*32*16*(20//ms))
        for u in range(1,n+1):
            record=pool.advance()[seed]
            check(record["update"]==u and (fixed or credit.updates==u),"private PPO clock")
            history.append(record)
            if u<=model.WARM:
                common.append(lib.digest(l.snapshot()))
            if u in POINTS or u==n:
                z=l.snapshot()
                check(all(int(a["step"])==12*u for a in z["adam"]["state"].values()), "Adam clock")
                ck=folder/f"u{u}.pt"
                t.save(z,ck)
                snapshots[str(u)]=dict(sha256=sha(ck),identity=lib.digest(z),rng=lib.digest(z["rng"]))
                print(robot,seed,arm,u,round(time.perf_counter()-start,2),flush=True)
    elapsed=time.perf_counter()-start
    write(folder/"progress.json",history)
    record=dict(initial=l.initial,points=snapshots,prefix=common,work=work,train_s=elapsed,credit_s=extra,
                progress=sha(folder/"progress.json"),used_estimate=selected)
    if not fixed:
        raw=bytes(work.pop("raw"))
        (folder/"requests.bin").write_bytes(raw)
        signals=np.stack(signals).reshape(n,4,16)
        moments=np.stack(moments)
        np.savez_compressed(folder/"inputs.npz",signal=signals,moment=moments)
        expected,state=replay_masks(n,d,seed,robot,arm,signals,moments)
        audit=old.policy.audit(raw,n)
        check(raw==expected and state==credit.state() and audit["reassignments"]==work["changes"]
              and work["fine"]==128*n and work["steps"]==6400*n and work["selections"]==4*n,"actual dispatch")
        record.update(inputs=sha(folder/"inputs.npz"),requests=sha(folder/"requests.bin"),audit=audit,
                      final_credit=credit.state())
    return record


def pair(root,j):
    robot=j["robot"]
    arms={}
    initial,prefix,rng,panels=set(),set(),set(),set()
    for k in j["needs"]:
        r=receipt(root,k)
        job=r["job"]
        a=job["arm"]
        folder=root/"runs"/k
        check(job["seed"]==j["seed"] and job["robot"]==robot and
              sha(folder/"u512.pt")==r["points"]["512"]["sha256"] and
              sha(folder/"progress.json")==r["progress"],"bound branch")
        initial.add(r["initial"])
        rng.add(tuple(r["points"][str(u)]["rng"] for u in POINTS))
        panels.add(json.dumps([v["strength"] for v in r["terminal"]]))
        if a in model.ARMS:
            check(sha(folder/"requests.bin")==r["requests"] and sha(folder/"inputs.npz")==r["inputs"]
                  and r["work"]["fine"]==65536 and r["work"]["steps"]==3276800,"equal requests")
            if a not in ("mixed","physical"):
                prefix.add(tuple(r["prefix"]))
        arms[a]=dict(panels=[old.prior.collapse(robot,r["terminal"][i:i+2])[0] for i in (0,2)],
                     train_s=r["train_s"],fine=r["work"]["fine"],credit_s=r["credit_s"])
    check(len(initial)==len(prefix)==len(rng)==len(panels)==1 and set(arms)==set(MODES),
          "paired training and tests")
    return dict(eligible=True,arms=arms)


def summary(root,j):
    cases=[receipt(root,f"pair-{j['robot']}-{s}")["arms"] for s in j["seeds"]]
    check(len(cases)==12 and len(set(j["seeds"]))==12,"training identities")
    def extract(a,k):
        return [[100*sum(p[k] for p in c[a]["panels"])/192 for c in cases]]
    metrics={a:{k:sum(sum(p[k] for p in c[a]["panels"]) for c in cases)
                for k in ("success","unsafe")} for a in MODES}
    controls=receipt(root,"control-"+j["robot"])["results"]
    comparisons={}
    for a in ("signed","stable"):
        for b in MODES:
            if a!=b:
                comparisons[a+"-vs-"+b]={k:stats.summary(extract(b,k),extract(a,k))
                                           for k in ("success","unsafe")}
    return dict(eligible=True,totals=metrics,paired_pp=comparisons,identities=len(cases),
                fixed_controls=controls,scenarios=192,formal_speedup=None)


def measure(root,folder,j):
    role=j["kind"]
    robot=j["robot"]
    if role=="pair":
        return pair(root,j)
    if role in ("summary","report"):
        states={k:read(root/f"state/{k}.json")["state"] for k in j["after"]}
        missing={k:v for k,v in states.items() if v!="done"}
        if role=="summary":
            r=dict(eligible=False,missing=missing) if missing else summary(root,j)
        else:
            r=dict(eligible=not missing,missing=missing,formal_speedup=None,
                   blocks={k:read(root/"runs"/k/"comparison.json") for k,v in states.items()
                           if k.startswith("summary-") and v=="done"})
        write(folder/"comparison.json",r)
        return r
    from robofidelity import cross22 as lib, platform26
    lib.t.set_num_threads(1)
    check(lib.mj.__version__=="4.2.0","native version")
    law=platform26.residual()
    if role=="control":
        controls={"zero":law}
        if robot=="g1":
            controls["ankle"]=platform26.residual(ff=False)
        return dict(eligible=True,results={k:old.panel(lib,robot,None,rule,SCENES)
                                          for k,rule in controls.items()})
    with patch.object(lib,"Task",law):
        if role=="check":
            parts=[run(lib,folder/k,robot,j["seed"],a,6)
                   for k,a in (("first","signed"),("repeat","signed"),("random","random"))]
            check(parts[0]["prefix"]==parts[1]["prefix"]==parts[2]["prefix"],"random warmup")
            return dict(eligible=all(parts[0][k]==parts[1][k] for k in ("progress","requests","final_credit"))
                        and parts[0]["points"]["6"]["identity"]==parts[1]["points"]["6"]["identity"],
                        warmup=parts[0]["prefix"],requests=parts[0]["requests"])
        check(role=="train" and tuple(j["panels"])==SCENES and j["updates"]==512,"native full PPO")
        r=run(lib,folder,robot,j["seed"],j["arm"],512)
        actor=old.actor(lib,robot,j["seed"],old.prior.load(lib,folder/"u512.pt",r["points"]["512"]))
        terminal=old.panel(lib,robot,actor,law,SCENES)
        return dict(eligible=True,terminal=terminal,**r)
