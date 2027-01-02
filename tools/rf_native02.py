"""Matched native Go2 and LEAP Hand continuing PPO. No offline fit, no extra teacher rollouts."""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import time

from robofidelity import credit02 as model, seat28 as rule
from tools import rf_finger29 as hand,rf_seat28 as study,rf_review27 as stats
from tools.rf_pool import read,write,check,sha
from tools.rf_drift29 import receipt

ROOT=Path(__file__).resolve().parents[1]
sim=study.sim
BATCHES={"dog02":("go","seatdog28"),"hand02":("hand","hand30")}
DRAWS=((0,0),(1,1))
AGES={"go":(448,256),"hand":(384,448)}
PANELS=(2739701,2739702)
OFFSETS=((6,3,16),(28,19,9))
REPS=32
PHASE="learning02"


def design(robot,after,plan):
    version=study.PY[robot]
    build="build-"+version
    nodes={build:study.node(robot,"build",hold=[f"../{after}/lanes-complete.json#plan","==",plan])}
    ids=study.SEEDS[robot]
    # One signed prefix is independently replayed from the same state before fan-out.
    first=study.prepare(nodes,robot,ids[0],AGES[robot][0],2,build)
    nodes["check"]=study.node(robot,"check",seed=ids[0],age=AGES[robot][0],state=first,
                              future=0,order=0,phase=PHASE,needs=[first])
    for age in AGES[robot]:
        keys=[]
        for i,s in enumerate(ids):
            name=first if (s,age)==(ids[0],AGES[robot][0]) else study.prepare(nodes,robot,s,age,2,"check")
            for f,o in DRAWS:
                arms=model.ARMS if (i+o)%2==0 else model.ARMS[::-1]
                k=study.group(nodes,robot,name,PHASE,f,o,arms,REPS,(16,32))
                for branch in nodes[k]["needs"]:
                    nodes[branch]["needs"].append("check")
                keys.append(k)
        nodes[f"summary-{age}"]=study.node(robot,"summary",age=age,after=keys)
    nodes["report"]=study.node(robot,"report",after=list(nodes))
    return nodes


def jobs(root):
    robot,past=BATCHES[root.name]
    old=root.parent/past
    plan=sha(old/"plan.json")
    check(plan==read(old/"registration.json")["plan"]==read(old/"lanes-complete.json")["plan"]
          and set(read(old/"lanes-complete.json")["states"].values())=={"done"},"native source")
    for rel in ("tools/rf_seat_native28.py","tools/rf_seat28.py","robofidelity/seat28.py"):
        check(sha(old/"repo"/rel)==sha(ROOT/rel),"protocol drift")
    nodes=design(robot,past,plan)
    long=root.parent/"long23"
    go=read(long/"receipts/b2-tile02.json")
    check(go["plan"]==sim.c.h.GPU==sha(long/"plan.json") and go["verified"],"signed parents")
    for j in nodes.values():
        if j["kind"]!="state":
            continue
        s,u=j["seed"],j["age"]
        if robot=="go":
            path=sim.c.h.checkpoint(root,s,u)
            h=go["models"][str(s)]["ck"][str(u)]
        else:
            group=next(k for k,v in sim.grip.BLOCKS.items() if s in v)
            base=receipt(root.parent/"handshare26",f"train-{group}-shared")
            check(base["mode"]=="pool6" and base["plan"]==sim.grip.HAND,"original hand cohort")
            source=base["observations"][str(s)]["saved"][str(u)]
            path=sim.grip.path(root,group,s,u)
            h=source["sha256"]
            j.update(group=group,actor=source["actor"])
        check(sha(path)==h,"parent changed")
        j["parent"]=h
    return nodes


def start(root,j):
    import torch as t
    t.set_num_threads(1)
    go=j["robot"]=="go"
    if go:
        lib=sim.c.libs(root,"py40")
        check(receipt(root,"build-py40")["files"]=={f.name:sha(f) for f in lib.glob("*.so")},"library")
        with patch.object(sim.lane,"bind",lambda _:sim.c.bind(root,"py40")):
            _,net,env,hi,lo=sim.c.h.inputs(root,j)
        scene=h=None
    else:
        h,net,scene,env=sim.grip.start(root,j)
        hi=lo=None
    check(env.n==rule.WIDTH[j["robot"]],"environment count")
    return SimpleNamespace(t=t,go=go,env=env,net=net,hi=hi,lo=lo,hand=h,sim=scene)


def observation(s,j,u):
    import numpy as np
    t=s.t
    shape=(s.env.n,12 if s.go else 16)
    draw=t.Generator().manual_seed(sim.stream(j,"noise",u))
    z=t.stack([t.randn(shape,generator=draw) for _ in range(32)])
    if u==0:
        first=t.Generator().manual_seed(sim.stream(j,"first",u))
        z[0]=t.randn(shape,generator=first)
    if s.go:
        from robofidelity.restore29 import urgency
        cmd=sim.lane.command(s.env.plan,s.env.clock)
        x=urgency(t,s.env,s.env,cmd).flatten().numpy()
    else:
        values=hand.signal(s,{"event":np.zeros(s.env.n)})
        x=4*values[:,0]-np.tanh(values[:,1])
    check(x.shape==(s.env.n,) and np.isfinite(x).all(),"physical ranking")
    return dict(x=x.copy()),z


def open_parent(root,j):
    with patch.object(sim,"start",start):
        return study.open_state(root,j)


def segment(s,z,data):
    if s.go:
        return model.contribution(z,*(data[k].reshape(32,s.env.n)
                                  for k in ("old","r","term","done","boot")))
    return model.contribution(z,*data[3:9])


def step(s,j,u,credit):
    import numpy as np
    tic=time.perf_counter()
    measured,z=observation(s,j,u)
    choice=credit.decide(measured["x"],sim.stream(j,"roster",u),j["arm"])
    mask=np.tile(choice.mask,(32,1))
    raw=rule.validate(mask,s.env.n)
    first=time.perf_counter()
    data=sim.collect(s,z,mask)
    second=time.perf_counter()
    value=segment(s,z,data)
    moment=credit.observe([(choice,value)])
    third=time.perf_counter()
    order=sim.update(s,j,u,data)
    row=dict(noise=sim.stamp(z),order=order,request=sim.stamp(mask),actor=sim.stamp(s.net.actor.state_dict()),
             scores=choice.scores.tolist(),used=choice.used_estimate,proxy=sim.stamp(value),
             prep_s=first-tic,physics_s=second-first,moment_s=third-second,learn_s=time.perf_counter()-third)
    return row,measured["x"],moment,raw


def check_repeat(root,j):
    results=[]
    for arm in ("signed","random"):
        s,ref=open_parent(root,j)
        credit=model.Credit(s.env.n,rule.K,12 if s.go else 16)
        row,_,m,_=step(s,dict(j,arm=arm),0,credit)
        results.append(dict(**{k:row[k] for k in ("noise","order","request","actor","proxy")},
                            learner=sim.learner(s),moment=sim.stamp(m),parent=ref["initial"]))
    return dict(eligible=results[0]==results[1],runs=results)


def branch(root,folder,j):
    import numpy as np
    s,ref=open_parent(root,j)
    state=model.Credit(s.env.n,rule.K,12 if s.go else 16)
    signals,moments,rows,exam=[],[],[],{}
    raw=bytearray()
    for u in range(j["updates"]):
        row,x,m,b=step(s,j,u,state)
        rows.append(row)
        signals.append(x)
        moments.append(m)
        raw.extend(b)
        if u+1 in j["points"]:
            path=folder/f"actor-{u+1}.pt"
            actor=sim.save_actor(s,path)
            tic=time.perf_counter()
            with patch.object(sim,"HAND_TEST",PANELS),patch.object(sim,"GO_TEST",OFFSETS):
                result=sim.judge(s,path,True)
            check(actor==row["actor"]==result["actor"],"bound judge")
            exam[str(u+1)]=dict(sha256=sha(path),score=result,judge_s=time.perf_counter()-tic)
            print(j["robot"],j["seed"],j["arm"],u+1,result["values"],flush=True)
    np.savez_compressed(folder/"inputs.npz",signal=np.stack(signals),moments=np.stack(moments))
    (folder/"requests.bin").write_bytes(raw)
    write(folder/"trace.json",rows)
    return dict(eligible=True,initial=ref["initial"],learner=ref["learner"],final=sim.learner(s),
                credit=state.state(),points=exam,substeps=rule.steps(j["robot"])*len(rows),
                evidence={f:sha(folder/f) for f in ("inputs.npz","requests.bin","trace.json")})


def pair(root,j):
    import numpy as np
    out={}
    starts=set()
    prefixes=set()
    for name in j["needs"]:
        r=receipt(root,name)
        spec=r["job"]
        arm=spec["arm"]
        n=rule.WIDTH[j["robot"]]
        state=model.Credit(n,rule.K,12 if j["robot"]=="go" else 16)
        check(all(j[k]==spec[k] for k in ("robot","phase","age","seed","future","order")),"pairing")
        folder=root/"runs"/name
        check(all(sha(folder/f)==h for f,h in r["evidence"].items()),"decision evidence")
        rows=read(folder/"trace.json")
        check(len(rows)==REPS and r["substeps"]==REPS*rule.steps(j["robot"]),"equal work")
        raw=bytearray()
        with np.load(folder/"inputs.npz",allow_pickle=False) as data:
            x=data["signal"]
            m=data["moments"]
        check(len(m)==len(x)==REPS,"stored proxy")
        for u,row in enumerate(rows):
            choice=state.decide(x[u],sim.stream(spec,"roster",u),arm)
            mask=np.tile(choice.mask,(32,1))
            check(row["request"]==sim.stamp(mask) and row["scores"]==choice.scores.tolist()
                  and row["used"]==choice.used_estimate,"selection replay")
            raw.extend(rule.validate(mask,n))
            state.commit(m[u])
        check(raw==(folder/"requests.bin").read_bytes() and state.state()==r["credit"],"request replay")
        starts.add((r["initial"],r["learner"],sim.stamp(x[0]),tuple((q["noise"],q["order"]) for q in rows)))
        if arm not in ("physical","mixed"):
            prefixes.add(tuple((q["request"],q["actor"],q["proxy"]) for q in rows[:model.WARM]))
        scores={}
        check(set(r["points"])=={"16","32"},"all panels")
        for u,entry in r["points"].items():
            verdict=entry["score"]
            check(sha(folder/f"actor-{u}.pt")==entry["sha256"] and
                  verdict["actor"]==rows[int(u)-1]["actor"],"exam identity")
            detail=verdict["detail"]
            v=detail["raw"]
            if j["robot"]=="go":
                check(tuple(map(tuple,detail["offsets"]))==OFFSETS and
                      (v["out_of"],v["worlds"])==(60,72) and int(v["mask"],16).bit_count()==v["strict"],
                      "Go2 case coverage")
                counts=[v[k] for k in ("strict","fall","joint_limit")]
            else:
                check(sim.hand_detail(list(PANELS),v)==detail,"hand audit")
                counts=[sum(case[k] for case in v) for k in ("success","drop","limit")]
            check(counts==verdict["values"],"scored counts")
            scores[u]=counts
        out[arm]=dict(scores=scores,used=sum(int(row["used"]) for row in rows),
                      train_s=sum(row[k] for row in rows for k in ("prep_s","physics_s","moment_s","learn_s")),
                      judge_s=sum(v["judge_s"] for v in r["points"].values()))
    check(len(starts)==len(prefixes)==1 and set(out)==set(model.ARMS),"paired noise and prefixes")
    return dict(eligible=True,arms=out,formal_speedup=None)


def summary(root,j):
    robot=j["robot"]
    records={}
    for name in j["after"]:
        r=receipt(root,name)
        spec=r["job"]
        check(j["age"]==spec["age"] and robot==spec["robot"],"same population")
        records[spec["seed"],spec["future"],spec["order"]]=r["arms"]
    ids=study.SEEDS[robot]
    check(len(records)==len(ids)*len(DRAWS),"paired trials")
    denominators=rule.PANEL[robot]
    blocks=[ids] if robot=="go" else list(sim.grip.BLOCKS.values())
    def value(arm,u,field,seed):
        return sum(records[seed,f,o][arm]["scores"][u][field] for f,o in DRAWS)
    def rates(arm,u,field):
        return [[100*value(arm,u,field,s)/(len(DRAWS)*denominators[field]) for s in block] for block in blocks]
    paired={}
    for a in ("signed","stable"):
        for b in model.ARMS:
            if a==b:
                continue
            paired[a+"-vs-"+b]={u:[stats.summary(rates(b,u,i),rates(a,u,i)) for i in range(3)]
                                   for u in ("16","32")}
    totals={k:{u:[sum(value(k,u,i,s) for s in ids) for i in range(3)] for u in ("16","32")}
            for k in model.ARMS}
    return dict(eligible=True,identity_count=len(ids),draws=len(DRAWS),denominators=denominators,
                totals=totals,paired_pp=paired,formal_speedup=None)


def measure(root,folder,job):
    role=job["kind"]
    if role=="build":
        if job["robot"]=="go":
            return sim.c.measure(root,folder,job)
        import mujoco
        return dict(eligible=mujoco.__version__=="4.2.0",version=mujoco.__version__)
    if role=="state":
        with patch.object(sim,"start",start),patch.object(sim,"observe",observation):
            return study.state(root,folder,job)
    if role=="check":
        return check_repeat(root,job)
    if role=="branch":
        return branch(root,folder,job)
    if role=="pair":
        return pair(root,job)
    states={k:read(root/f"state/{k}.json")["state"] for k in job["after"]}
    missing={k:v for k,v in states.items() if v!="done"}
    if role=="summary":
        out=dict(eligible=False,missing=missing) if missing else summary(root,job)
    else:
        check(role=="report","stage")
        out=dict(eligible=not missing,missing=missing,formal_speedup=None,
                 ages={k:read(root/"runs"/k/"comparison.json") for k,v in states.items()
                       if k.startswith("summary-") and v=="done"})
    write(folder/"comparison.json",out)
    return out
