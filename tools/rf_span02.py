"""Franka only: continuous exposure, within-episode switching and an online allocation experiment."""
from __future__ import annotations

from pathlib import Path
import os
import time
from unittest.mock import patch

from robofidelity import span02 as policy,trigger27
from tools import rf_cross02 as prior,rf_fork02 as origin
from tools.rf_drift29 import receipt
from tools.rf_pool import check,read,write,sha
from tools.rf_reconcile26 import signature

ROOT=Path(__file__).resolve().parents[1]
AFTER="supportb02"
METERS={s:2740600+i for i,s in enumerate((prior.SEEDS[0]-1,*prior.SEEDS))}
MORE=(2740751,2740752,2740753,2740754)
ALL=prior.SCENES+MORE


def design(fp):
    def cpu(k,**fields):
        return dict(kind=k,python="py42",cpu=True,robot="panda",source=origin.PARENT,**fields)
    jobs={"check":cpu("check",seed=prior.SEEDS[0]-1,
                       hold=[f"../{AFTER}/lanes-complete.json#plan","==",fp])}
    for b in range(2):
        keys=[]
        for i,s in enumerate(prior.SEEDS[b*12:b*12+12]):
            n=i%len(policy.MODES)
            roles=policy.MODES[n:]+policy.MODES[:n]
            jobs[f"reference-{s}"]=cpu("existing",seed=s,needs=["check"])
            for a in (roles if not b else roles[::-1]):
                jobs[f"train-{s}-{a}"]=cpu("span",seed=s,arm=a,steps=512,panels=list(ALL),
                    meter=METERS[s] if a in policy.PROBES else None,needs=["check"])
            k=f"pair-{s}"
            jobs[k]=cpu("pair",seed=s,needs=[f"reference-{s}",*[f"train-{s}-{a}" for a in policy.MODES]])
            keys.append(k)
        jobs[f"summary-{b}"]=cpu("summary",group=b,after=keys)
    jobs["report"]=cpu("report",after=list(jobs))
    return jobs


def jobs(root):
    prior_dir=root.parent/"cross02"
    check(sha(prior_dir/"plan.json")==read(prior_dir/"lanes-complete.json")["plan"]==origin.PARENT,
          "first original study")
    check(len(set(ALL))==8 and set(ALL).isdisjoint(METERS.values()),"internal and external separation")
    for name in ("robofidelity/cross22.py","robofidelity/trigger27.py","robofidelity/platform26.py",
                 "tools/rf_cross02.py","tools/rf_trigger27.py"):
        check(sha(ROOT/name)==sha(prior_dir/"repo"/name),"task and sampling unchanged")
    predecessor=root.parent/AFTER
    h=sha(predecessor/"plan.json")
    check(h==read(predecessor/"registration.json")["plan"],"CPU predecessor")
    return design(h)


def run(lib,folder,s,arm,steps):
    t=lib.t
    check(steps in (10,50,512) and lib.ROLL==32 and lib.HORIZON["panda"]==80,"task dimensions")
    folder.mkdir(exist_ok=True)
    clock=time.perf_counter()
    pool=lib.Cohort(lib.Native("panda",16,1),1,16,"cpu")
    l=pool.admit(0,s)
    state=policy.History(arm,s)
    probes=[]
    billing=[]
    ages=[]
    trace=[]
    points={}
    def probe():
        # This is a dedicated four-world training signal. It is never a held-out test.
        rng=lib.digest(l.random.get_state())
        tic=time.perf_counter()
        z=lib.evaluate("panda",l.actor,METERS[s],n=4)
        billing.append(time.perf_counter()-tic)
        check(z["trials"]==4 and z["step_ms"]==1 and z["scenario"]==METERS[s] and
              rng==lib.digest(l.random.get_state()),"training probe")
        probes.append(dict(update=l.update,**z))
        return z["cumulative_reward"]/80.
    def choose(method,robot,ident,u,tick,obs,*args):
        global_tick=32*u+tick
        check(robot=="panda" and ident==s and method=="coins" and u==l.update and
              global_tick==8*len(ages),"private segment clock")
        if global_tick%policy.LENGTH==0:
            x=trigger27.boundary("panda",obs.detach().double().numpy())
            state.begin(x)
        ages.append(l.task.age.tolist())
        return state.ready[(global_tick%policy.LENGTH)//8].copy()
    measured=arm in policy.PROBES
    before=probe() if measured else None
    with patch.object(trigger27,"choose",choose),trigger27.dispatch(lib,l,"coins",{}) as ledger:
        for u in range(1,steps+1):
            trace.append(pool.advance()[s])
            check(l.update==u,"PPO clock")
            if u%policy.BLOCK_UPDATES==0:
                after=probe() if measured else None
                state.finish(after-before if measured else None)
                before=after
            if u in prior.POINTS or u==steps:
                z=l.snapshot()
                check(all(int(r["step"])==u*12 for r in z["adam"]["state"].values()),"Adam clock")
                f=folder/f"u{u}.pt"
                t.save(z,f)
                points[str(u)]=dict(sha256=sha(f),identity=lib.digest(z),rng=lib.digest(z["rng"]))
                print(arm,s,u,round(time.perf_counter()-clock,2),flush=True)
    if steps==512:
        state.finish(None)
    training=time.perf_counter()-clock
    packed=bytes(ledger.pop("raw"))
    meter=policy.audit(arm,s,state.decisions,packed)
    check(meter["fine_each"]==steps*8 and ledger["steps"]==6400*steps and
          meter["switches"]>=ledger["changes"] and len(probes)==((min(51,steps//10)+1) if measured else 0),
          "equal work and full logging")
    (folder/"requests.bin").write_bytes(packed)
    write(folder/"allocation.json",dict(decisions=state.decisions,probes=probes,clocks=ages,probe_s=billing))
    write(folder/"progress.json",trace)
    actual=sum(v==0 for group in ages[::10] for v in group)
    return dict(train_s=training,initial=l.initial,points=points,work=ledger,probe_s=sum(billing),
                extra_steps=len(probes)*4*80*20,phase_starts=len(ages[::10])*16,aligned=actual,
                audit=meter,proof={k:sha(folder/k) for k in ("requests.bin","allocation.json","progress.json")})


def reference(lib,root,law,s):
    d=root.parent/"cross02"
    sheets={}
    for a in ("random","physical","signed","fixed1","fixed2"):
        k=f"train-panda-{s}-{a}"
        v=receipt(d,k)
        check(v["plan"]==origin.PARENT and v["job"]["seed"]==s and v["job"]["arm"]==a,"reference")
        z=prior.old.prior.load(lib,d/"runs"/k/"u512.pt",v["points"]["512"])
        actor=prior.old.actor(lib,"panda",s,z)
        fresh=prior.old.panel(lib,"panda",actor,law,MORE)
        sheets[a]=dict(terminal=v["terminal"]+fresh,initial=v["initial"],train_s=v["train_s"],
                       rng=[v["points"][str(u)]["rng"] for u in prior.POINTS],
                       receipt=sha(d/f"receipts/{k}.json"),steps=v["work"]["steps"])
    return dict(eligible=True,existing=sheets)


def check_training(lib,folder,s):
    x,y=(run(lib,folder/a,s,a,10) for a in ("quartile","measure"))
    check(x["points"]["10"]["identity"]==y["points"]["10"]["identity"] and
          all(x["proof"][k]==y["proof"][k] for k in ("requests.bin","progress.json")),
          "measurement changed original learner")
    p,q=(run(lib,folder/name,s,"progress",50) for name in ("p","q"))
    check(p["points"]["50"]["identity"]==q["points"]["50"]["identity"]
          and all(p["proof"][k]==q["proof"][k] for k in ("requests.bin","progress.json")),
          "feedback repeat")
    a,b=[read(folder/n/"allocation.json") for n in ("p","q")]
    check(a["decisions"]==b["decisions"] and a["probes"]==b["probes"] and len(a["decisions"])==5,
          "changed intervention")
    return dict(eligible=True,unmodified=x["points"]["10"]["identity"],repeated=p["points"]["50"]["identity"],
                policy=signature(a["decisions"]),probe=signature(a["probes"]))


def grade(terminal):
    check([r["result"]["scenario"] for r in terminal]==list(ALL),"native evaluation order")
    def subset(panels):
        totals=[prior.old.prior.collapse("panda",panels[i:i+2])[0] for i in (0,2)]
        return {k:sum(v[k] for v in totals) for k in ("success","unsafe")}
    return dict(original=subset(terminal[:4]),fresh=subset(terminal[4:]),
                scenes=signature([r["strength"] for r in terminal]))


def paired(root,j):
    s=j["seed"]
    previous=receipt(root,f"reference-{s}")["existing"]
    result={}
    bindings=set()
    actual={}
    for a,z in previous.items():
        result["old-"+a]=dict(**grade(z["terminal"]),train_s=z["train_s"],steps=z["steps"],extra_steps=0)
        bindings.add((z["initial"],tuple(z["rng"]),result["old-"+a]["scenes"]))
    for arm in policy.MODES:
        key=f"train-{s}-{arm}"
        v=actual[arm]=receipt(root,key)
        d=root/"runs"/key
        check(v["job"]["seed"]==s and v["job"]["arm"]==arm and
              all(sha(d/name)==h for name,h in v["proof"].items()) and
              all(sha(d/f"u{u}.pt")==p["sha256"] for u,p in v["points"].items()),"source files")
        a=read(d/"allocation.json")
        check(v["audit"]==policy.audit(arm,s,a["decisions"],(d/"requests.bin").read_bytes()),
              "replay every choice")
        if arm in policy.PROBES:
            check([r["update"] for r in a["probes"]]==list(range(0,511,10))
                  and all(p["scenario"]==METERS[s] for p in a["probes"]),"internal readout timing")
            for i,q in enumerate(a["decisions"][:51]):
                r,b=a["probes"][i:i+2]
                check(q["gain"]==b["cumulative_reward"]/80.-r["cumulative_reward"]/80.,"pre-post return")
        else:
            check(not a["probes"],"free comparison")
        check(len(a["clocks"])==512*4 and v["audit"]["fine_each"]==4096 and
              v["work"]["steps"]==3276800,"exposure balance")
        result[arm]=dict(**grade(v["terminal"]),train_s=v["train_s"],steps=v["work"]["steps"],
                         extra_steps=v["extra_steps"],probe_s=v["probe_s"],switches=v["audit"]["switches"],
                         aligned=v["aligned"],phase_starts=v["phase_starts"])
        bindings.add((v["initial"],tuple(v["points"][str(u)]["rng"] for u in prior.POINTS),result[arm]["scenes"]))
    a,b=actual["measure"],actual["quartile"]
    check(len(bindings)==1 and a["terminal"]==b["terminal"] and all(
          a["points"][str(u)]["identity"]==b["points"][str(u)]["identity"] for u in prior.POINTS)
          and all(a["proof"][k]==b["proof"][k] for k in ("requests.bin","progress.json")),"neutral identity")
    return dict(eligible=True,values=result,formal_speedup=None)

PAIRS=(("eighty","eight"),("eighty","shift"),("eighty","forty"),("eighty","old-random"),
       ("quartile","eighty"),("measure","quartile"),("progress","measure"),("progress","reverse"),
       ("progress","physical"),("progress","eighty"),("progress","old-random"),("progress","old-fixed1"))


def summary(groups):
    check(len(groups) in (1,2) and all(len(v)==12 for v in groups),"identity groups")
    result={}
    def col(arm,k):
        return [[x[arm][k] for x in group] for group in groups]
    for a,b in PAIRS:
        contrasts={}
        for panel in ("original","fresh"):
            def values(arm,field):
                return [[100*v[field]/192. for v in z] for z in col(arm,panel)]
            contrasts[panel]={k:prior.stats.summary(values(b,k),values(a,k)) for k in ("success","unsafe")}
        contrasts["training_ratio"]=prior.stats.summary(col(b,"train_s"),col(a,"train_s"),"ratio")
        result[a+"-vs-"+b]=contrasts
    return result


def measure(root,folder,j):
    kind=j["kind"]
    if kind=="pair":
        return paired(root,j)
    if kind in ("summary","report"):
        states={k:read(root/f"state/{k}.json")["state"] for k in j["after"]}
        missing={k:v for k,v in states.items() if v!="done"}
        groups=[]
        if not missing:
            trials=[j] if kind=="summary" else [receipt(root,f"summary-{b}")["job"] for b in (0,1)]
            for v in trials:
                rows=[receipt(root,k) for k in v["after"]]
                i=v["group"]
                check([q["job"]["seed"] for q in rows]==list(prior.SEEDS[i*12:i*12+12]),"paired parents")
                groups.append([q["values"] for q in rows])
        r=dict(eligible=not missing,missing=missing,measurements=summary(groups) if groups else {},
               formal_speedup=None,identities=sum(map(len,groups)))
        write(folder/"comparison.json",r)
        return r
    from robofidelity import cross22 as lib,platform26
    lib.t.set_num_threads(1)
    if os.nice(0)<15:
        os.nice(15-os.nice(0))
    law=platform26.residual()
    s=j["seed"]
    with patch.object(lib,"Task",law):
        if kind=="check":
            return check_training(lib,folder,s)
        if kind=="existing":
            return reference(lib,root,law,s)
        check(kind=="span" and j["steps"]==512 and tuple(j["panels"])==ALL and
              j["meter"]==(METERS[s] if j["arm"] in policy.PROBES else None),"unaltered measurements")
        r=run(lib,folder,s,j["arm"],512)
        actor=prior.old.actor(lib,"panda",s,prior.old.prior.load(lib,folder/"u512.pt",r["points"]["512"]))
        z=prior.old.panel(lib,"panda",actor,law,ALL)
        return dict(eligible=True,terminal=z,**r)
