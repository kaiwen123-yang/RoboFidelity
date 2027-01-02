"""Fork one real native PPO update. Change only the high-precision roster of its first eight actions."""
from __future__ import annotations

from pathlib import Path
import os
import copy
import time
from unittest.mock import patch

from robofidelity import fork02 as trial, trigger27, transfer27, credit02
from tools import rf_cross02 as original, rf_review27 as stats
from tools.rf_drift29 import receipt
from tools.rf_pool import read,write,sha,check

ROOT=Path(__file__).resolve().parents[1]
PANELS=(2740101,2740102)
AGES=(256,448,64)
BLOCKS={"fork02":(0,"cross02"),"forkb02":(1,"shadow02")}
PARENT="6257538d7618fe5fb2f3a59ab9d21b397fd8899e3451d6fb1c766a5ad82478f5"


def design(block,prior,binding):
    def native(k,**kw):
        return dict(cpu=True,kind=k,python="py42",block=block,**kw)
    ids=original.SEEDS[12*block:12*block+12]
    tasks={}
    for r in original.ROBOTS:
        tasks["verify-"+r]=native("verify",robot=r,seed=ids[0],age=AGES[0],parent=PARENT,
             hold=[f"../{prior}/lanes-complete.json#plan","==",binding])
    for age in AGES:
        per={r:[] for r in original.ROBOTS}
        for s in ids:
            for r in original.ROBOTS:
                key=f"effect-{r}-{s}-{age}"
                tasks[key]=native("effect",robot=r,seed=s,age=age,parent=PARENT,panels=list(PANELS),
                                  needs=["verify-"+r])
                per[r].append(key)
        for r in per:
            tasks[f"summary-{r}-{age}"]=native("summary",robot=r,age=age,after=per[r])
    tasks["report"]=native("report",after=list(tasks))
    return tasks


def jobs(root):
    block,batch=BLOCKS[root.name]
    for name in {"cross02",batch}:
        d=root.parent/name
        check(sha(d/"plan.json")==read(d/"registration.json")["plan"],"previous plan")
    ref=root.parent/"cross02"
    check(sha(ref/"plan.json")==PARENT and not set(PANELS)&set(original.SCENES),"cross02 inputs")
    for path in ("robofidelity/cross22.py","robofidelity/platform26.py","robofidelity/trigger27.py",
                 "robofidelity/transfer27.py","robofidelity/credit02.py","tools/rf_cross02.py",
                 "tools/rf_trigger27.py","tools/rf_transfer27.py"):
        check(sha(ref/"repo"/path)==sha(ROOT/path),"original changed "+path)
    return design(block,batch,sha(root.parent/batch/"plan.json"))


def source(lib,root,j,terminal=True):
    import numpy as np
    batch=root.parent/"cross02"
    check(sha(batch/"plan.json")==j["parent"]==PARENT,"training origin")
    s,r,u=j["seed"],j["robot"],j["age"]
    ident=f"train-{r}-{s}-random"
    if terminal:
        end=read(batch/"lanes-complete.json")
        check(end["plan"]==PARENT and end["states"][ident]=="done","signed branch")
    v=receipt(batch,ident)
    check(v["job"]["seed"]==s and v["job"]["robot"]==r and v["job"]["arm"]=="random"
          and u in AGES and v["work"]["steps"]==3276800,"parent random computation")
    folder=batch/"runs"/ident
    ref=v["points"][str(u)]
    z=original.old.prior.load(lib,folder/f"u{u}.pt",ref)
    check(v["inputs"]==sha(folder/"inputs.npz") and z["initial"]==v["initial"] and
          z["seed"]==s and z["robot"]==r and z["update"]==u,"parent binding")
    history=credit02.Credit(16,4,lib.SIZES[r][-1])
    with np.load(folder/"inputs.npz",allow_pickle=False) as data:
        prefix=data["moment"][:u].copy()
    check(prefix.shape==(u,4,history.d),"history")
    for moment in prefix:
        history.commit(moment)
    return z,dict(checkpoint=ref["sha256"],inputs=v["inputs"],identity=ref["identity"],
                  initial=z["initial"],moment_count=history.updates,
                  scores=credit02.signed_scores(history.history).tolist())


def prepare(lib,ck):
    pool,l=transfer27.start(lib,ck["robot"],ck["seed"])
    transfer27.load_learner(lib,l,copy.deepcopy(ck))
    # The checkpoint excludes the simulator. Begin a new episode, then advance 16 fine actions.
    with patch.object(lib,"ROLL",16),patch.object(l,"learn",l.window.clear):
        pool.advance()
    check(not l.window and l.update==ck["update"],"warmup cannot train")
    saved=transfer27.snapshot(lib,l)
    pre=l.task.observe().clone()
    ranks=trigger27.boundary(l.task.robot,pre.detach().double().numpy())
    masks=trial.quota_masks(ranks,ck["robot"],ck["seed"],ck["update"])
    return pool,l,saved,dict(signal=ranks.tolist(),masks=masks,visible=lib.digest(pre),
            parent=lib.digest(lib.t.from_numpy(saved[0]),*saved[1:]),age=l.task.age.tolist())


def capture(lib,pool,l,saved,masks,noise):
    import numpy as np
    transfer27.restore(lib,l,saved)
    check(len(l.window)==0,"existing samples")
    sample=l.sample
    def split():
        if len(l.window)==1:
            l.random.manual_seed(noise)
        return sample()
    def choose(method,robot,seed,u,tick,*args):
        check(tick in (0,8,16,24) and l.update==u and method=="coins","immutable masks")
        return masks[tick//8].copy()
    def packet():
        rows=l.window.copy()
        l.window.clear()
        return rows
    with patch.object(l,"sample",split),patch.object(l,"learn",packet), \
         patch.object(trigger27,"choose",choose),trigger27.dispatch(lib,l,"coins",{}) as work:
        rows=pool.advance()[l.task.seed]
    actual=np.unpackbits(np.frombuffer(work["raw"],dtype="u1"),bitorder="little").reshape(32,16)
    check(np.array_equal(actual,masks.repeat(8,axis=0)) and work["steps"]==6400,"actual schedule")
    return rows,work["physics_s"]


def direct_extreme(lib,pool,l,saved,masks,noise):
    """Check the two reconstructed packets with fresh native physics, including reset and bootstrap."""
    import numpy as np
    transfer27.restore(lib,l,saved)
    env=pool.plant
    sample=l.sample
    def split():
        if len(l.window)==1:
            l.random.manual_seed(noise)
        return sample()
    def step(ctrl,force):
        indices=masks[(len(l.window)-1)//8]
        previous=env.m.opt.timestep
        try:
            for i,d in enumerate(env.d):
                steps=20 if indices[i] else 10
                d.ctrl[:]=ctrl[i].numpy()
                if env.robot=="g1":
                    d.xfrc_applied[1,:2]=force[i].numpy()
                env.m.opt.timestep=.02/steps
                lib.mj.mj_step(env.m,d,nstep=steps)
                check(not any(w.number for w in d.warning),"independent reference")
        finally:
            env.m.opt.timestep=previous
        env.q.copy_(lib.t.from_numpy(np.stack([d.qpos for d in env.d])))
        env.v.copy_(lib.t.from_numpy(np.stack([d.qvel for d in env.d])))
    with patch.object(l,"sample",split),patch.object(l,"learn",lambda: l.window.copy()), \
            patch.object(env,"step",step):
        result=pool.advance()[l.task.seed]
    l.window.clear()
    return result


def seed(j,label,k):
    return credit02.key("fork02",j["robot"],j["age"],j["seed"],label,k)


def rollout(lib,pool,l,saved,conditions,noise,verify=False):
    rows=[]
    seconds=0.
    masks=conditions["masks"]
    for group in masks[:5]:
        data,cost=capture(lib,pool,l,saved,group,noise)
        rows.append(data)
        seconds+=cost
    rows.extend(trial.combine(lib,rows,masks))
    if verify:
        for i in (5,6):
            actual=direct_extreme(lib,pool,l,saved,masks[i],noise)
            check(lib.digest(actual)==lib.digest(rows[i]),"direct extreme does not match spliced data")
    return rows,seconds


def update(lib,l,ck,rows,permutation):
    """Execute the unchanged 12 Adam steps. The old optimizer must never alias any branch."""
    t=lib.t
    check(not l.window,"stale window")
    transfer27.load_learner(lib,l,copy.deepcopy(ck))
    l.window=list(rows)
    l.random.manual_seed(permutation)
    start=time.perf_counter()
    log=l.learn()
    elapsed=time.perf_counter()-start
    check(not l.window and l.update==ck["update"]+1 and
          all(int(u["step"])==12*l.update for u in l.opt.state.values()),"one PPO update")
    theta=t.cat([x.detach().reshape(-1) for x in l.actor.parameters()]).clone()
    check(bool(t.isfinite(theta).all()),"nonfinite actor")
    return theta,dict(learn_s=elapsed,stats=log,actor=lib.digest(l.actor.state_dict()),
                      optimizer=lib.digest(l.opt.state_dict()),rng=lib.digest(l.random.get_state()))


def verify(lib,ck,j):
    pool,l,saved,z=prepare(lib,ck)
    noise=seed(j,"noise",0)
    packets,_=rollout(lib,pool,l,saved,z,noise,True)
    again,_=capture(lib,pool,l,saved,z["masks"][4],noise)
    check(lib.digest(packets[4])==lib.digest(again),"actual random control changed")
    order=seed(j,"order",0)
    _,a=update(lib,l,ck,packets[4],order)
    update(lib,l,ck,packets[0],seed(j,"order",1))
    _,b=update(lib,l,ck,again,order)
    fields=("actor","optimizer","rng","stats")
    check(all(a[k]==b[k] for k in fields),"update repeat")
    return dict(eligible=True,random=lib.digest(again),ppo={k:a[k] for k in fields},
                high=lib.digest(packets[5]),low=lib.digest(packets[6]),start=z["parent"])


def effect(lib,law,folder,ck,ref,j):
    import numpy as np
    t=lib.t
    pool,l,saved,conditions=prepare(lib,ck)
    ms=conditions["masks"]
    outcomes=[]
    first=set()
    second=set()
    clocks={}
    weights={}
    trajectories=[]
    tic=time.perf_counter()
    for f in range(2):
        transfer27.load_learner(lib,l,copy.deepcopy(ck))
        packets,cost=rollout(lib,pool,l,saved,conditions,seed(j,"noise",f))
        first.add(lib.digest(packets[0][0][:4]))
        second.add(lib.digest(packets[0][1][1]))
        trajectories.append(dict(future=f,noise=seed(j,"noise",f),steps=5*6400,physics_s=cost,
                                windows=[lib.digest(q) for q in packets]))
        for o in range(2):
            choices={}
            theta={}
            order=seed(j,"order",o)
            for k,x in zip(trial.NAMES,packets,strict=True):
                params,record=update(lib,l,ck,x,order)
                check(clocks.setdefault(o,record["rng"])==record["rng"],"optimizer order drift")
                theta[k]=params.double()
                weights[f"f{f}_o{o}_{k}"]=params.numpy()
                start=time.perf_counter()
                z=original.old.panel(lib,j["robot"],l.actor,law,j["panels"])
                count,_=original.old.prior.collapse(j["robot"],z)
                choices[k]=dict(**record,judge_s=time.perf_counter()-start,raw=z,
                                 success=count["success"],unsafe=count["unsafe"],
                                 reward=sum(x["result"]["cumulative_reward"] for x in z)/len(z))
            for k,v in choices.items():
                v.update(actor_error=float((theta[k]-theta["all_high"]).square().sum()))
            outcomes.append(dict(future=f,order=o,permutation=order,choices=choices))
            print(j["robot"],j["seed"],j["age"],f,o,[v["success"] for v in choices.values()],flush=True)
    check(len(first)==1 and len(second)==len(set(clocks.values()))==2 and
          lib.digest(ck)==ref["identity"],"crossed draws, fixed current action and unmodified parent")
    check(len({lib.digest([v["strength"] for v in a["raw"]]) for z in outcomes for a in z["choices"].values()})==1,"common tests")
    np.savez_compressed(folder/"actors.npz",**weights)
    data=dict(conditions=dict(conditions,masks=ms.astype(int).tolist()),source=ref,
              outcomes=outcomes,trajectories=trajectories,first_action=next(iter(first)),
              predicted_bin=int(np.argmax(ref["scores"])),cases=len(j["panels"])*48)
    write(folder/"evidence.json",data)
    return dict(eligible=True,estimate=trial.analyse(data),parent=ref["identity"],seconds_inside=time.perf_counter()-tic,
                evidence=sha(folder/"evidence.json"),weights=sha(folder/"actors.npz"),formal_speedup=None)


def flatten(d,prefix=""):
    for k,v in d.items():
        name=prefix+k
        if isinstance(v,dict):
            yield from flatten(v,name+"/")
        else:
            yield name,v


def summarize(rows):
    """Keep the two development blocks separate when drawing private identities."""
    check(len(rows) in (1,2) and all(len(group)==12 for group in rows),"independent parents")
    groups=[[dict(flatten(x)) for x in g] for g in rows]
    first=groups[0][0]
    check(all(r.keys()==first.keys() for g in groups for r in g),"comparable metrics")
    empty=[[0.]*len(g) for g in groups]
    return {name:stats.summary(empty,[[r[name] for r in g] for g in groups]) for name in first}


def collect(root,j):
    group=[]
    for key in j["after"]:
        r=receipt(root,key)
        p=root/"runs"/key
        check(sha(p/"actors.npz")==r["weights"] and sha(p/"evidence.json")==r["evidence"],"raw evidence")
        x=read(p/"evidence.json")
        check(trial.analyse(x)==r["estimate"] and r["job"]["age"]==j["age"]
              and j["robot"]==r["job"]["robot"],"comparison")
        group.append(r["estimate"])
    return dict(eligible=True,metrics=summarize([group]),parents=len(group),formal_speedup=None)


def measure(root,folder,j):
    k=j["kind"]
    if k in ("summary","report"):
        states={s:read(root/f"state/{s}.json")["state"] for s in j["after"]}
        missing={name:v for name,v in states.items() if v!="done"}
        if k=="report":
            result=dict(eligible=not missing,missing=missing,formal_speedup=None,
                        results={s:receipt(root,s)["metrics"] for s,v in states.items()
                                 if s.startswith("summary-") and v=="done"})
        else:
            result=dict(eligible=False,missing=missing) if missing else collect(root,j)
        write(folder/"comparison.json",result)
        return result
    from robofidelity import cross22 as lib,platform26
    if hasattr(os,"nice") and os.nice(0)<15:
        os.nice(15-os.nice(0))
    lib.t.set_num_threads(1)
    law=platform26.residual()
    with patch.object(lib,"Task",law):
        ck,ref=source(lib,root,j)
        if k=="verify":
            return verify(lib,ck,j)
        check(k=="effect" and tuple(j["panels"])==PANELS and len(set(PANELS))==2,"two private panels")
        return effect(lib,law,folder,ck,ref,j)
