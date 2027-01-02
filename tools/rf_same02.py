"""Compare one and eight paired ticks on real native Go2 and LEAP continuations."""
from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import patch
from tools import rf_native02 as n
from tools.rf_pool import read,write,check,sha
from tools.rf_drift29 import receipt
from robofidelity import credit02 as model

ROOT=Path(__file__).resolve().parents[1]
BATCH={"dogpair02":("go","dog02"),"fingerpair02":("hand","hand02")}
MODES=("neutral8","paired1","split1","paired8","split8")
sim=n.sim


def design(robot,prior,fp):
    def node(kind,**kw):
        return n.study.node(robot,kind,**kw)
    plan={"source":node("source",prior=prior,fp=fp,hold=[f"../{prior}/lanes-complete.json#plan","==",fp])}
    for age in n.AGES[robot]:
        keys=[]
        for i,seed in enumerate(n.study.SEEDS[robot]):
            state=f"state-{robot}-{age}-{seed}"
            for f,o in n.DRAWS:
                common=dict(seed=seed,age=age,state=state,future=f,order=o,phase=n.PHASE,
                            updates=n.REPS,points=[16,32])
                label=f"{robot}-{age}-{seed}-{f}-{o}"
                prior_key=f"{n.PHASE}-{label}-random"
                methods=MODES[1:] if (i+o)%2==0 else MODES[:0:-1]
                sub=[]
                for mode in ("neutral8",*methods):
                    key=label+"-"+mode
                    arm="random" if mode=="neutral8" else "signed"
                    needs=["source"] if mode=="neutral8" else [label+"-neutral8"]
                    plan[key]=node("matched",**common,mode=mode,arm=arm,prior=prior,
                                   compare=prior_key,needs=needs)
                    sub.append(key)
                key="pair-"+label
                plan[key]=node("pair",**common,needs=sub)
                keys.append(key)
        plan[f"summary-{age}"]=node("summary",age=age,after=keys)
    plan["report"]=node("report",after=list(plan))
    return plan


def jobs(root):
    robot,name=BATCH[root.name]
    d=root.parent/name
    h=sha(d/"plan.json")
    old=read(d/"registration.json")
    check(old["plan"]==h,"training branch binding")
    for f in ("tools/rf_native02.py","tools/rf_seat_native28.py","robofidelity/credit02.py",
              "tools/rf_seat28.py","tools/rf_cpu_lane.py","robofidelity/dex26.py"):
        check(sha(ROOT/f)==sha(d/"repo"/f),"frozen learner and judge")
    plan=design(robot,name,h)
    for j in plan.values():
        if j["kind"]=="matched":
            ref=old["jobs"][j["compare"]]
            check(all(j[k]==ref[k] for k in ("seed","phase","age","order","future","state","points","updates")),
                  "old random branch")
    return plan


def control(s,z,h):
    """All worlds use the coarse route for h ticks. Pay for the full-width clone, not just the probes."""
    import numpy as np
    check(h in (1,8),"matched horizon")
    before=sim.snapshot(s)
    if s.go:
        s.env.p.count[:]=0
        rows=s.env.rollout(s.net,z[:h],s.lo)
        vals=[s.t.stack([row[a] for row in rows]) for a in (3,4,5,6,7)]
        info=model.contribution(z[:h],*vals)
        steps=512*20*h
        check(int(s.env.p.count[1])==steps and not s.env.p.warnings(),"shadow physics")
    else:
        randn=s.t.randn
        cursor=0
        def draw(*a,**kw):
            nonlocal cursor
            if kw.get("generator") is not s.net.gen:
                return randn(*a,**kw)
            check(a==((1024,16),) and cursor<h,"noise")
            cursor+=1
            return z[cursor-1]
        with patch.object(s.hand,"ROLLOUT",h),patch.object(s.t,"randn",draw), \
                s.sim.run(np.full((h,1024),5,dtype=np.int32)) as calls:
            data=s.net.collect(s.env)
        check(cursor==h and calls[5]==h*1024,"hand shadow")
        info=model.contribution(z[:h],*data[3:9])
        steps=1024*10*h
    sim.restore(s,before)
    check(sim.stamp(before)==sim.stamp(sim.snapshot(s)),"physical parent restored")
    return info,steps


def record(s,j,u,credit):
    import numpy as np
    tic=time.perf_counter()
    signals,z=n.observation(s,j,u)
    x=signals["x"]
    d=credit.decide(x,sim.stream(j,"roster",u),j["arm"])
    mask=np.tile(d.mask,(32,1))
    raw=n.rule.validate(mask,s.env.n)
    a=time.perf_counter()
    h=int(j["mode"][-1])
    low,extra=control(s,z,h)
    b=time.perf_counter()
    data=sim.collect(s,z,mask)
    c=time.perf_counter()
    if s.go:
        fields=[data[k].reshape(32,s.env.n)[:h] for k in ("old","r","term","done","boot")]
    else:
        fields=[v[:h] for v in data[3:9]]
    actual=model.contribution(z[:h],*fields)
    # This checks the full set of unchanged worlds, including all their reset contingencies.
    check(np.array_equal(actual[~d.mask],low[~d.mask]),"unassigned world changed")
    delta=actual-low
    value=actual if j["mode"].startswith("split") else delta
    m=credit.observe([(d,value)])
    mark=time.perf_counter()
    order=sim.update(s,j,u,data)
    row=dict(noise=sim.stamp(z),order=order,request=sim.stamp(mask),actor=sim.stamp(s.net.actor.state_dict()),
             scores=d.scores.tolist(),used=d.used_estimate,proxy=sim.stamp(value),extra=extra,
             prep_s=a-tic,probe_s=b-a,physics_s=c-b,moment_s=mark-c,learn_s=time.perf_counter()-mark,
             high_norm=float(np.square(actual[d.fine]).sum()),low_norm=float(np.square(low[d.fine]).sum()),
             difference_norm=float(np.square(delta[d.fine]).sum()))
    return row,x,m,raw


def branch(root,folder,j):
    import numpy as np
    prior=root.parent/j["prior"]
    previous=receipt(prior,j["compare"])
    source=j["compare"]
    old=prior/"runs"/source
    check(sha(old/"trace.json")==previous["evidence"]["trace.json"],"true old branch")
    ref=read(old/"trace.json")
    s,base=n.open_parent(prior,j)
    check(base["initial"]==previous["initial"] and previous["learner"]==base["learner"],"same parent")
    credit=model.Credit(s.env.n,128,12 if s.go else 16)
    signals,moments,trace,raw,tests=[],[],[],bytearray(),{}
    first=None
    for u in range(j["updates"]):
        row,x,m,requests=record(s,j,u,credit)
        check(all(row[k]==ref[u][k] for k in ("noise","order")),"sampling or optimization order")
        if not first and any(row[k]!=ref[u][k] for k in ("actor","request")):
            first=u+1
        signals.append(x)
        moments.append(m)
        trace.append(row)
        raw.extend(requests)
        if u+1 in j["points"]:
            ck=folder/f"actor-{u+1}.pt"
            actor=sim.save_actor(s,ck)
            tic=time.perf_counter()
            with patch.object(sim,"HAND_TEST",n.PANELS),patch.object(sim,"GO_TEST",n.OFFSETS):
                verdict=sim.judge(s,ck,True)
            check(actor==verdict["actor"]==row["actor"],"actor binding")
            tests[str(u+1)]=dict(sha256=sha(ck),score=verdict,judge_s=time.perf_counter()-tic)
            print(j["mode"],j["seed"],u+1,verdict["values"],flush=True)
    np.savez_compressed(folder/"inputs.npz",signal=np.stack(signals),moments=np.stack(moments))
    write(folder/"trace.json",trace)
    (folder/"requests.bin").write_bytes(raw)
    ok=first is None or first>model.WARM
    final=sim.learner(s)
    if j["mode"]=="neutral8":
        ok=ok and first is None and final==previous["final"] and all(
            v["score"]==previous["points"][u]["score"] for u,v in tests.items())
    return dict(eligible=ok,first=first,initial=base["initial"],learner=base["learner"],final=final,
                points=tests,credit=credit.state(),substeps=n.rule.steps(j["robot"])*len(trace),
                extra_steps=sum(q["extra"] for q in trace),probe_s=sum(q["probe_s"] for q in trace),
                evidence={k:sha(folder/k) for k in ("inputs.npz","requests.bin","trace.json")})


def pair(root,j):
    import numpy as np
    states={}
    data={}
    for k in j["needs"]:
        r=receipt(root,k)
        job=r["job"]
        mode=job["mode"]
        check(all(j[f]==job[f] for f in ("age","robot","seed","future","order","state")),"pair")
        f=root/"runs"/k
        check(all(sha(f/a)==b for a,b in r["evidence"].items()),"raw input")
        with np.load(f/"inputs.npz",allow_pickle=False) as bank:
            x,m=bank["signal"],bank["moments"]
        rows=read(f/"trace.json")
        state=model.Credit(x.shape[1],128,m.shape[-1])
        blob=bytearray()
        for u,row in enumerate(rows):
            decision=state.decide(x[u],sim.stream(job,"roster",u),job["arm"])
            mask=np.tile(decision.mask,(32,1))
            check(row["request"]==sim.stamp(mask) and decision.scores.tolist()==row["scores"],"replay")
            blob.extend(n.rule.validate(mask,len(x[u])))
            state.commit(m[u])
        check(len(rows)==n.REPS and state.state()==r["credit"] and blob==(f/"requests.bin").read_bytes(),
              "all requests")
        check(r["extra_steps"]==int(mode[-1])*10240*n.REPS,"physical overhead")
        for point,exam in r["points"].items():
            check(sha(f/f"actor-{point}.pt")==exam["sha256"] and
                  rows[int(point)-1]["actor"]==exam["score"]["actor"],"score provenance")
        states[mode]=tuple(v["actor"] for v in rows[:model.WARM])
        data[mode]=dict(scores={u:v["score"]["values"] for u,v in r["points"].items()},
                        extra_steps=r["extra_steps"],primary_steps=r["substeps"],probe_s=r["probe_s"],
                        elapsed_s=r["seconds"],differences=[sum(v[w] for v in rows)
                         for w in ("high_norm","low_norm","difference_norm")])
    check(set(data)==set(MODES) and len(set(states.values()))==1,"same starting trajectory")
    return dict(eligible=True,arms=data,formal_speedup=None)


def summarize(root,j):
    records=[receipt(root,k) for k in j["after"]]
    robot=j["robot"]
    z={(r["job"]["seed"],r["job"]["future"],r["job"]["order"]):r["arms"] for r in records}
    groups=[n.study.GO] if robot=="go" else list(sim.grip.BLOCKS.values())
    check(len(z)==len(n.study.SEEDS[robot])*2,"draw pairs")
    def values(arm,k):
        d=n.rule.PANEL[robot][k]
        return [[100*sum(z[s,f,o][arm]["scores"]["32"][k] for f,o in n.DRAWS)/(2*d)
                 for s in group] for group in groups]
    results={a+"-vs-"+b:[n.stats.summary(values(b,k),values(a,k)) for k in range(3)]
             for a,b in (("paired1","split1"),("paired8","split8"),("paired8","paired1"),
                         ("paired1","neutral8"),("paired8","neutral8"))}
    return dict(eligible=True,comparisons=results,age=j["age"],identities=len(z)//2,formal_speedup=None)


def measure(root,folder,j):
    role=j["kind"]
    if role=="source":
        d=root.parent/j["prior"]
        check(sha(d/"plan.json")==read(d/"lanes-complete.json")["plan"]==j["fp"],"handoff")
        return dict(eligible=True,original=j["fp"])
    if role=="matched":
        return branch(root,folder,j)
    if role=="pair":
        return pair(root,j)
    states={k:read(root/f"state/{k}.json")["state"] for k in j["after"]}
    missing={k:v for k,v in states.items() if v!="done"}
    if role=="summary":
        r=dict(eligible=False,missing=missing) if missing else summarize(root,j)
    else:
        check(role=="report","task")
        r=dict(eligible=not missing,missing=missing,states=states,formal_speedup=None,
               by_age={k:read(root/"runs"/k/"comparison.json") for k,v in states.items()
                       if k.startswith("summary-") and v=="done"})
    write(folder/"comparison.json",r)
    return r
