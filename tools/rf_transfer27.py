"""Native G1 and Franka PPO with the same private precision budget and separate task criteria."""
from __future__ import annotations
from pathlib import Path
import json
import time
from unittest.mock import patch

from robofidelity import transfer27 as x
from tools import rf_platform26 as prior,rf_review27 as analysis
from tools.rf_pool import read,write,sha,check

PLATFORM="cdcc480314badba5de7ca4bad28430c864de0cddbfd75f13bb8f6d0d13f33bb6"
CATALOG="a41f51c7dfe497e743cf16a87478a2a8d285f764abda80bc2f0b60f361385c00"
HISTORY="8a27e37ea8bfb1d364848f3d299b423d2e822a2aa33edd92e4baa3600aa49f41"
ROBOTS=prior.AGENTS
SPLIT={1:prior.SEEDS[:6],2:prior.SEEDS[6:]}
POINTS=prior.POINTS
SEEN=prior.EVAL
NEW=(2729101,2729102)
PANELS=SEEN+NEW
WINDOWS=8
UPDATES=512
MS=(1,2)
BASIC=("fixed1","fixed2")
LEARN=("energy","exchange","reverse")
CONTROLS=("random","mechanical",*LEARN)


def design():
    jobs={"source":dict(kind="source"),
          "release":dict(kind="release",needs=["source"],hold=["../history27/lanes-complete.json#plan","==",HISTORY])}
    for name in ROBOTS:
        for ms in MS:
            jobs[f"guard-{name}-{ms}"]=dict(kind="guard",robot=name,ms=ms,seed=prior.SEEDS[0],needs=["release"])
    for name in ROBOTS:
        guards=[f"guard-{name}-{ms}" for ms in MS]
        jobs["basic-"+name]=dict(kind="basic",robot=name,needs=guards)
        for seed in prior.SEEDS:
            for ms in MS:
                jobs[f"fixed{ms}-{name}-{seed}"]=dict(kind="fixed",robot=name,ms=ms,seed=seed,needs=guards)
    for age in x.AGES:
        for s in prior.SEEDS:
            for name in ROBOTS:
                jobs[f"label-{name}-{age}-{s}"]=dict(kind="label",robot=name,seed=s,age=age,
                        windows=WINDOWS,needs=[f"guard-{name}-{ms}" for ms in MS])
        for name in ROBOTS:
            for group in SPLIT:
                jobs[f"fit-{name}-{age}-{group}"]=dict(kind="fit",robot=name,age=age,target_group=group,
                    fit=list(SPLIT[3-group]),test=list(SPLIT[group]),
                    needs=[f"label-{name}-{age}-{s}" for s in prior.SEEDS])
    for i,seed in enumerate(prior.SEEDS):
        g=1 if seed in SPLIT[1] else 2
        order=x.ARMS[i%len(x.ARMS):]+x.ARMS[:i%len(x.ARMS)]
        for arm in order if i%2==0 else order[::-1]:
            for name in ROBOTS:
                fits=[f"fit-{name}-{age}-{g}" for age in x.AGES] if arm in LEARN else []
                jobs[f"train-{name}-{seed}-{arm}"]=dict(kind="train",robot=name,arm=arm,
                    seed=seed,group=g,updates=UPDATES,panels=list(PANELS),points=list(POINTS),
                    needs=[f"guard-{name}-{ms}" for ms in MS]+fits)
    jobs["report"]=dict(kind="report",after=list(jobs))
    return {k:dict(**j,cpu=True,python="py42") for k,j in jobs.items()}


def existing(root,robot,s,ms):
    old=root.parent/"platform26"
    key=f"{robot}-ppo-{ms}-{s}"
    member=old/"upload/members.json"
    check(sha(member)==CATALOG,"source ledger")
    meta=read(member)
    def file(name):
        f=old/name
        check(sha(f)==meta[name]["sha256"] and f.stat().st_size==meta[name]["bytes"],"prior "+name)
        return f
    z=read(file(f"receipts/{key}.json"))
    check(z["id"]==key and z["plan"]==PLATFORM and z["eligible"] and
          z["job"]["robot"]==robot and z["job"]["ms"]==ms and z["job"]["seed"]==s and
          z["job"]["worlds"]==x.WORLD and z["job"]["panels"]==list(SEEN) and
          z["job"]["points"]==list(POINTS),"prior experiment")
    models={}
    for u in POINTS:
        p=file(f"runs/{key}/u{u}.pt")
        check(sha(p)==z["checkpoints"][str(u)]["sha256"],"weights")
        models[u]=p
    return z,models


def binding(root):
    old=root.parent/"platform26"
    check(sha(old/"plan.json")==read(old/"lanes-complete.json")["plan"]==PLATFORM,"parents")
    check(read(old/"upload/verified.json")["members"]==CATALOG and
          sha(root.parent/"history27/plan.json")==HISTORY,"dependencies")
    hashes={}
    for name in ROBOTS:
        for s in prior.SEEDS:
            for ms in MS:
                z,models=existing(root,name,s,ms)
                hashes[z["id"]]=[z["checkpoints"][str(u)]["sha256"] for u in POINTS]
    return hashes


def jobs(root):
    d=design()
    from tools.rf_reconcile26 import signature
    d["source"]["bindings"]=signature(binding(root))
    return d


def load(lib,f,reference):
    check(sha(f)==reference["sha256"],"model hash")
    ck=lib.t.load(f,map_location="cpu",weights_only=True)
    check(lib.digest(ck)==reference["identity"],"identity")
    return ck


def initial(lib,root,robot,seed,ms,age):
    z,models=existing(root,robot,seed,ms)
    ck=load(lib,models[age],z["checkpoints"][str(age)])
    p,l=x.start(lib,robot,seed)
    x.load_learner(lib,l,ck)
    return z,p,l


def guard(lib,root,j,law):
    name,s,ms=j["robot"],j["seed"],j["ms"]
    ref,_=existing(root,name,s,ms)
    p,l=x.start(lib,name,s)
    check(l.initial==ref["initial"],"initial network")
    with x.dispatch(lib,l,20//ms) as work:
        for i in range(64):
            check(p.advance()[s]["update"]==i+1,"private clock")
    h=lib.digest(l.snapshot())
    check(h==ref["checkpoints"]["64"]["identity"],"fixed path no longer matches")
    panel=x.evaluate_panel(lib,name,l.actor,SEEN[0],law)
    check(panel["result"]==ref["scores"]["64"][0],"judge changed")
    # At least 160 steps cross the first episode reset for both tasks.
    audit=[]
    for _ in range(5):
        _,z=x.label_window(lib,p,l,probe=True,sensitivity=len(audit)==0)
        audit.append(z)
    return dict(eligible=True,fixed64=h,verified_windows=len(audit),decisions=work["actions"],
                microsteps=work["steps"],mixture=audit)


def label(lib,root,folder,j):
    import numpy as np
    z,p,l=initial(lib,root,j["robot"],j["seed"],1,j["age"])
    dense,rows=[],[]
    for i in range(j["windows"]):
        data,cost=x.label_window(lib,p,l,probe=i==0,sensitivity=i in (0,3,7))
        dense.append(data)
        rows.append(cost)
    dest=folder/"labels.npz"
    np.savez_compressed(dest,**{k:np.stack([y[k] for y in dense]) for k in dense[0]})
    check(l.update==j["age"],"frozen learner updated")
    return dict(eligible=True,sha256=sha(dest),rows=rows,parent=z["checkpoints"][str(j["age"])],
                previous_episode_state="fresh",elapsed_actions=32*j["windows"])


def prior_receipt(root,k):
    z=read(root/f"receipts/{k}.json")
    check(z["id"]==k and z["eligible"] and z["plan"]==sha(root/"plan.json"),"bound task "+k)
    return z


def labels(root,job,s):
    import numpy as np
    k=f"label-{job['robot']}-{job['age']}-{s}"
    q=prior_receipt(root,k)
    file=root/f"runs/{k}/labels.npz"
    check(q["sha256"]==sha(file) and q["job"]["seed"]==s,"sample")
    with np.load(file,allow_pickle=False) as data:
        return {k:np.copy(v) for k,v in data.items()}


def fit(root,folder,j):
    import numpy as np
    check(tuple(j["test"])==SPLIT[j["target_group"]] and
          tuple(j["fit"])==SPLIT[3-j["target_group"]],"cross fit")
    train=[labels(root,j,s) for s in j["fit"]]
    def field(k):
        a=np.concatenate([v[k] for v in train])
        return a.reshape(-1,a.shape[-1])
    reg=x.fit(field("x"),field("y"))
    dest=folder/"fitted.npz"
    np.savez(dest,**reg)
    # At this point the fit is immutable. Evaluate only after saving it.
    masks=x.subsets()
    scores={}
    for seed in j["test"]:
        t=labels(root,j,seed)
        samples=[]
        for i in range(WINDOWS):
            z=t["x"][i]
            y=x.predict(reg,z)
            values=x.evaluate(masks,t["constant"][i],t["linear"][i],t["quad"][i])
            def cost(scores):
                mask=np.zeros((1,x.WORLD))
                mask[0,np.argsort(-scores,kind="stable")[:x.QUOTA]]=1
                return float(x.evaluate(mask,t["constant"][i],t["linear"][i],t["quad"][i])[0])
            samples.append(dict(random=float(values.mean()),post=float(values.min()),mechanical=cost(t["risk"][i]),
                         energy=cost(y[:,0]),exchange=cost(y[:,1]),reverse=cost(-y[:,1])))
        scores[str(seed)]=samples
    return dict(eligible=True,model=sha(dest),parents=j["fit"],scored=scores,subsets=len(masks))


def model(root,j,age):
    import numpy as np
    k=f"fit-{j['robot']}-{age}-{j['group']}"
    r=prior_receipt(root,k)
    check(j["seed"] in r["job"]["test"] and j["seed"] not in r["parents"],"leakage")
    f=root/f"runs/{k}/fitted.npz"
    check(sha(f)==r["model"],"regression weights")
    with np.load(f,allow_pickle=False) as v:
        return {k:np.copy(z) for k,z in v.items()},r["model"]
def panels(lib,name,actor,law,all_sets=True):
    return [x.evaluate_panel(lib,name,actor,v,law) for v in (PANELS if all_sets else SEEN)]


def basic(lib,root,j,law):
    from robofidelity.platform26 import residual
    name=j["robot"]
    ref,_=existing(root,name,prior.SEEDS[0],1)
    zero=panels(lib,name,None,law)
    check([z["result"] for z in zero[:2]]==ref["zero"],"residual control")
    alternate=panels(lib,name,None,residual(ff=False)) if name=="g1" else None
    return dict(eligible=True,zero=zero,ankle=alternate)


def fixed(lib,root,j,law):
    name=j["robot"]
    z,_,l=initial(lib,root,name,j["seed"],j["ms"],UPDATES)
    terminal=panels(lib,name,l.actor.eval(),law)
    check([a["result"] for a in terminal[:2]]==z["scores"]["512"],"fixed evaluation drift")
    return dict(eligible=True,terminal=terminal,history=z["scores"],reference=z["id"],
                checkpoint=z["checkpoints"]["512"],initial=z["initial"],fixed_actions=z["decisions"])


def train(lib,root,folder,j,law):
    name,seed,arm=j["robot"],j["seed"],j["arm"]
    check(j["panels"]==list(PANELS) and j["updates"]==UPDATES and
          seed in SPLIT[j["group"]] and arm in x.ARMS,"train binding")
    table={a:model(root,j,a) for a in x.AGES} if arm in LEARN else {}
    models={k:m for k,(m,h) in table.items()}
    p,l=x.start(lib,name,seed)
    ref,_=existing(root,name,seed,1)
    check(l.initial==ref["initial"],"initial state")
    progress=folder/"progress.jsonl"
    scores={}
    models_out={}
    exams=0.
    tic=time.perf_counter()
    with progress.open("x") as f,x.dispatch(lib,l,arm,models) as work:
        for u in range(1,UPDATES+1):
            row=p.advance()[seed]
            check(row["update"]==u,"learner clock")
            print(json.dumps(row,allow_nan=False),file=f)
            if u in POINTS:
                f.flush()
                z=l.snapshot()
                check(all(int(o["step"])==u*12 for o in z["adam"]["state"].values()),"Adam")
                path=folder/f"u{u}.pt"
                lib.t.save(z,path)
                models_out[u]=dict(sha256=sha(path),identity=lib.digest(z))
                ck=load(lib,path,models_out[u])
                actor,_=lib.network(l.task.dimension,p.plant.m.nu,"cpu",seed)
                actor.load_state_dict(ck["actor"])
                start=time.perf_counter()
                results=panels(lib,name,actor.eval(),law,u==UPDATES)
                exams+=time.perf_counter()-start
                scores[u]=[r["result"] for r in results[:2]]
                if u==UPDATES:
                    terminal=results
                print(name,arm,seed,u,sum(y["success"] for y in scores[u]),flush=True)
    elapsed=time.perf_counter()-tic
    masks=folder/"masks.bin"
    masks.write_bytes(bytes.fromhex("".join(work.pop("windows"))))
    check(work["actions"]==WORLD_WORK and masks.stat().st_size*8==WORLD_WORK,"work")
    check(work["steps"]==3276800 and work["fine"]==65536,"equal precision budget")
    return dict(eligible=True,initial=l.initial,work=work,masks=sha(masks),clocks=elapsed,exam_s=exams,
                models={k:v for k,(_,v) in table.items()},progress=sha(progress),points=models_out,
                history=scores,terminal=terminal,scope="CPU native cohorts. No device timing credit.")


WORLD_WORK=UPDATES*x.ROLL*x.WORLD


def collapse(name,trials):
    """Original 96 cases or additional 96 cases. Fixed bins and one failure time per world."""
    check(len(trials)==2,"two panels")
    success=unsafe=0
    counts=[[0,0,0] for _ in range(3)]
    timing=[0]*3
    bits=[]
    for z in trials:
        r=z["result"]
        check(len(z["strength"])==len(z["failed_at"])==r["trials"]==48,"case count")
        success+=r["success"]
        unsafe+=r["unsafe"]
        for amp,t,hold in zip(z["strength"],z["failed_at"],r["hold"],strict=True):
            j=sum(amp>cut for cut in ((65,125) if name=="g1" else (12,24)))
            counts[j][0]+=1
            counts[j][1]+=int(hold>=10)
            counts[j][2]+=int(t>=0)
            if t>=0:
                timing[sum(t>=k for k in ((22,27) if name=="g1" else (16,46)))]+=1
            bits.append(int(hold>=10))
    check(sum(bits)==success and sum(timing)==unsafe,"case agreement")
    return dict(success=success,unsafe=unsafe,bins=counts,timing=timing),bits


def evaluate_cohort(name,trials):
    panel={}
    for label,indices in (("previous",slice(0,2)),("additional",slice(2,4))):
        arms={}
        profiles={}
        for k,data in trials.items():
            if len(data)!=len(prior.SEEDS):
                continue
            perf={}
            for seed in prior.SEEDS:
                v=data[seed][indices]
                identities=[(r["result"]["scenario"],r["strength"]) for r in v]
                check([q[0] for q in identities]==list(PANELS[indices]),"case seeds")
                check(profiles.setdefault("cases",identities)==identities,"unequal perturbations")
                perf[seed]=collapse(name,v)
            arms[k]=perf
        summary={}
        import numpy as np
        for k,perf in arms.items():
            def take(d,field):
                return [[100*d[s][0][field]/96 for s in group] for group in SPLIT.values()]
            rows=[r[0] for r in perf.values()]
            stats=dict(success=sum(z["success"] for z in rows),unsafe=sum(z["unsafe"] for z in rows),
                       cases=len(rows)*96,timing=np.sum([z["timing"] for z in rows],axis=0).tolist(),
                       bins=np.sum([z["bins"] for z in rows],axis=0).tolist(),
                       per_id={s:[perf[s][0]["success"],perf[s][0]["unsafe"]] for s in prior.SEEDS})
            stats["comparisons"]={}
            for ref in ("zero","ankle","fixed1","fixed2","periodic","stagger","mechanical","random","energy"):
                if ref==k or ref not in arms:
                    continue
                q=arms[ref]
                flips=[a-b for s in prior.SEEDS for a,b in zip(perf[s][1],q[s][1],strict=True)]
                stats["comparisons"][ref]=dict(lost=flips.count(-1),gained=flips.count(1),
                    **{m:analysis.summary(take(q,m),take(perf,m)) for m in ("success","unsafe")})
            summary[k]=stats
        panel[label]=summary
    return panel


def report(root,job):
    states={k:read(root/f"state/{k}.json")["state"] for k in job["after"]}
    results={}
    for name in ROBOTS:
        trials={}
        costs={}
        proxies={}
        signatures={}
        for k,state in states.items():
            if state!="done":
                continue
            row=prior_receipt(root,k)
            j=row["job"]
            if j.get("robot")!=name:
                continue
            if j["kind"]=="basic":
                for typ in ("zero","ankle"):
                    if row[typ] is not None:
                        trials[typ]={s:row[typ] for s in prior.SEEDS}
            elif j["kind"] in ("fixed","train"):
                arm=j["arm"] if j["kind"]=="train" else "fixed"+str(j["ms"])
                seed=j["seed"]
                check(signatures.setdefault(seed,row["initial"])==row["initial"],"change at initialization")
                check(seed not in trials.setdefault(arm,{}),"duplicate subject")
                trials[arm][seed]=row["terminal"]
                if j["kind"]=="train":
                    masks=root/f"runs/{k}/masks.bin"
                    check(sha(masks)==row["masks"] and masks.stat().st_size*8==WORLD_WORK and
                          sum(b.bit_count() for b in masks.read_bytes())==WORLD_WORK//4,"private budget")
                    costs.setdefault(arm,[]).append(dict(**row["work"],train_with_saves=row["clocks"]-row["exam_s"]))
            elif j["kind"]=="fit":
                for seed,v in row["scored"].items():
                    proxies.setdefault(str(j["age"]),{})[seed]={
                        key:sum(a[key]/max(a["random"],1e-12) for a in v)/len(v)
                        for key in ("post","mechanical","energy","exchange","reverse")}
        results[name]=dict(scores=evaluate_cohort(name,trials),costs=costs,
                           coverage={k:len(v) for k,v in trials.items()},relative_proxy=proxies)
    return dict(eligible=all(s=="done" for s in states.values()),results=results,
                exceptions={k:s for k,s in states.items() if s!="done"},
                scope="Twelve paired identities per morphology, native CPU development only. Common panels repeated. No frozen device qualification.")


def measure(root,folder,j):
    from tools.rf_reconcile26 import signature
    kind=j["kind"]
    if kind=="source":
        h=signature(binding(root))
        return dict(eligible=h==j["bindings"],bindings=h,earlier=PLATFORM)
    if kind=="release":
        end=read(root.parent/"history27/lanes-complete.json")
        return dict(eligible=end["plan"]==HISTORY,parent=end["plan"])
    if kind=="report":
        z=report(root,j)
        write(folder/"comparison.json",z)
        return z
    if kind=="fit":
        return fit(root,folder,j)
    from robofidelity import cross22 as lib
    from robofidelity.platform26 import residual
    check(lib.mj.__version__=="4.2.0" and str(lib.t.__version__)=="2.8.0+cu128","CPU stack")
    lib.t.set_num_threads(1)
    law=residual()
    if kind=="basic":
        # Construct each controller from the unmodified Task, never wrap a feedback law twice.
        return basic(lib,root,j,law)
    with patch.object(lib,"Task",law):
        if kind=="guard":
            return guard(lib,root,j,law)
        if kind=="label":
            return label(lib,root,folder,j)
        if kind=="fixed":
            return fixed(lib,root,j,law)
        check(kind=="train","unknown study")
        return train(lib,root,folder,j,law)
