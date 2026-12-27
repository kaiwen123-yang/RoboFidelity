"""CPU timing experiment — preserve the native PPO workload. Reuse controls; no GPU or judge admission."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from unittest.mock import patch

from robofidelity import trigger27 as policy, transfer27 as base
from tools import rf_transfer27 as prior, rf_review27 as review
from tools.rf_pool import check, read, write, sha
from tools.rf_reconcile26 import signature

TRANSFER = "1b32babeb34387f8f8682bdb87dc4fdfc6c87763db467eb5c20f478c5d526d7d"
ARCHIVE = "a9f02b29218c33dbd1a0a13939bbf6783419f2301cb88fca9a00df9859982135"
FRESH = (2730101,2730102)
PANELS = (*prior.PANELS,*FRESH)
WINDOWS = 32
SEEDS = prior.prior.SEEDS
OLD = (*prior.BASIC,*base.ARMS)
PAIRS = (("local8","refresh"),("local8","coins"),("local8","inverse"),
         ("local8","warning"),("local8","motion"),("local8","exchange"),
         ("refresh","exchange"),("coins","random"),("motion","mechanical"),("warning","coins"))


def old_root(root):
    return root.parent/"transfer27"


def old_batch(root):
    b=review.Batch(root.parent,"transfer27")
    digest=hashlib.sha256((json.dumps(b.files,sort_keys=True)+"\n").encode()).hexdigest()
    check(b.h==TRANSFER and digest==ARCHIVE and set(b.states.values())=={"done"}, "published source")
    return b


def binding(root):
    old=old_batch(root)
    files=prior.binding(root)
    for key,j in old.plan["jobs"].items():
        if j["kind"] not in ("train","fit"):
            continue
        r=old.receipt(key)
        file,h=("u512.pt",r["points"]["512"]["sha256"]) if j["kind"]=="train" else ("fitted.npz",r["model"])
        path=f"runs/{key}/{file}"
        check(old.files[path]["sha256"]==h==sha(old.top/path), "training source "+key)
        files[key]=h
    return signature(files)


def design(digest):
    jobs=dict(source=dict(kind="source",inputs=digest,
                 hold=["../transfer27/lanes-complete.json#plan","==",TRANSFER]))
    for robot in prior.ROBOTS:
        guard="guard-"+robot
        jobs[guard]=dict(kind="guard",robot=robot,seed=SEEDS[0],needs=["source"])
        jobs["control-"+robot]=dict(kind="control",robot=robot,needs=[guard])
    for age in base.AGES:
        for seed in SEEDS:
            for robot in prior.ROBOTS:
                jobs[f"label-{robot}-{age}-{seed}"]=dict(kind="label",robot=robot,seed=seed,
                  age=age,windows=WINDOWS,needs=["guard-"+robot])
        for robot in prior.ROBOTS:
            for target in prior.SPLIT:
                jobs[f"fit-{robot}-{age}-{target}"]=dict(kind="fit",robot=robot,age=age,target_group=target,
                    fit=list(prior.SPLIT[3-target]),test=list(prior.SPLIT[target]),
                    needs=[f"label-{robot}-{age}-{s}" for s in SEEDS])
    for i,seed in enumerate(SEEDS):
        group=1 if seed in prior.SPLIT[1] else 2
        order=policy.METHODS[i%6:]+policy.METHODS[:i%6]
        for arm in order:
            for robot in prior.ROBOTS:
                needs=["guard-"+robot]
                if arm in ("local8","inverse"):
                    needs.extend(f"fit-{robot}-{age}-{group}" for age in base.AGES)
                jobs[f"train-{robot}-{seed}-{arm}"]=dict(kind="train",robot=robot,arm=arm,
                     group=group,seed=seed,updates=512,panels=list(PANELS),needs=needs)
        for arm in OLD:
            for robot in prior.ROBOTS:
                jobs[f"prior-{robot}-{seed}-{arm}"]=dict(kind="prior",robot=robot,seed=seed,arm=arm,
                     needs=["guard-"+robot])
    jobs["report"]=dict(kind="report",after=list(jobs))
    return {k:dict(v,cpu=True,python="py42") for k,v in jobs.items()}


def jobs(root):
    check(len(set(PANELS))==6 and len(SEEDS)==12 and len(policy.METHODS)==6,"coverage")
    return design(binding(root))


def guard(lib,root,job,law):
    import numpy as np
    name,seed=job["robot"],job["seed"]
    h=old_batch(root).receipt(f"train-{name}-{seed}-exchange")
    p,l=base.start(lib,name,seed)
    frozen={u:prior.model(old_root(root),dict(robot=name,seed=seed,group=1),u)[0] for u in base.AGES}
    check(l.initial==h["initial"],"learner initialization")
    with policy.dispatch(lib,l,"refresh",frozen,freeze=True):
        for _ in range(64):
            p.advance()
    check(lib.digest(l.snapshot())==h["points"]["64"]["identity"],"original order changed")
    replay=base.evaluate_panel(lib,name,l.actor,prior.SEEN[0],law)
    check(replay["result"]==h["history"]["64"][0],"independent judge")
    state=base.snapshot(lib,l)
    noise=l.random.get_state().clone()
    # Four short windows and one original 32-action trace have different bootstraps.
    # Compare the physical states and actor inputs before the changed GAE, using four consecutive chunks.
    long,_=base.branch(lib,p,l,20)
    end=base.snapshot(lib,l)
    base.restore(lib,l,state)
    chunks=[]
    for _ in range(4):
        with patch.object(lib,"ROLL",8),patch.object(base,"ROLL",8):
            data,_=base.branch(lib,p,l,20)
            chunks.append(data)
    actual=base.snapshot(lib,l)
    check(np.array_equal(end[0],actual[0]) and
          all(lib.t.equal(a,b) for a,b in zip(end[2:],actual[2:],strict=True)) and
          all(lib.t.equal(v,actual[1][k]) for k,v in end[1].items()) and
          not lib.t.equal(noise,actual[-1]), "physics, clock or random stream")
    fields=("obs","raw","basis","score","reward","term")
    for k in fields:
        check(lib.t.equal(lib.t.cat([x[k] for x in chunks]),long[k]),"chunked field "+k)
    base.restore(lib,l,state)
    samples=[]
    for i in range(18):
        _,info=policy.short_window(lib,p,l,probe=i in (0,16),check_reference=i==0)
        samples.append(info["mean"])
    return dict(eligible=True,original=h["points"]["64"]["identity"],fields=fields,windows=len(samples),
                label_costs=samples)


def label(lib,root,folder,j):
    import numpy as np
    z,p,l=prior.initial(lib,root,j["robot"],j["seed"],1,j["age"])
    arrays, rows=[],[]
    for i in range(j["windows"]):
        x,cost=policy.short_window(lib,p,l,probe=i==0,check_reference=i in (0,12,28))
        arrays.append(x)
        rows.append(cost)
    dest=folder/"labels.npz"
    np.savez_compressed(dest,**{k:np.stack([v[k] for v in arrays]) for k in arrays[0]})
    check(l.update==j["age"] and not l.window and len(rows)==WINDOWS, "frozen actor")
    return dict(eligible=True,sha256=sha(dest),rows=rows,parent=z["checkpoints"][str(j["age"])])


def actor(lib,robot,seed,z):
    nq,nv,nu=lib.SIZES[robot]
    check((z["robot"],z["seed"],z["update"])==(robot,seed,512),"snapshot")
    f,_=lib.network(nq+nv+nu+3,nu,"cpu",seed)
    f.load_state_dict(z["actor"])
    return f.eval()


def panel(lib,name,f,law,order=PANELS):
    return [base.evaluate_panel(lib,name,f,s,law) for s in order]


def original(lib,root,j,law):
    from robofidelity import platform26
    name=j["robot"]
    b=old_batch(root)
    if j["kind"]=="control":
        old=b.receipt("basic-"+name)
        result={}
        for key in ("zero","ankle"):
            if old[key] is None:
                continue
            which=law if key=="zero" else platform26.residual(ff=False)
            results=panel(lib,name,None,which)
            check(results[:4]==old[key],"controller")
            result[key]=results
        return dict(eligible=True,controls=result)
    s,arm=j["seed"],j["arm"]
    if arm in prior.BASIC:
        row=b.receipt(f"{arm}-{name}-{s}")
        _,paths=prior.existing(root,name,s,int(arm[-1]))
        ref=row["checkpoint"]
        file=paths[512]
    else:
        k=f"train-{name}-{s}-{arm}"
        row=b.receipt(k)
        ref=row["points"]["512"]
        file=b.top/f"runs/{k}/u512.pt"
    ck=prior.load(lib,file,ref)
    check(ck["initial"]==row["initial"],"fixed initialization")
    f=actor(lib,name,s,ck)
    check(panel(lib,name,f,law,(prior.PANELS[2],))[0]==row["terminal"][2],"replay old panel")
    return dict(eligible=True,terminal=row["terminal"]+panel(lib,name,f,law,FRESH),initial=row["initial"],
                checkpoint=ref,prior=row["id"])


def train(lib,root,folder,j,law):
    import time
    name,s,arm=j["robot"],j["seed"],j["arm"]
    check(arm in policy.METHODS and j["panels"]==list(PANELS) and
          s in prior.SPLIT[j["group"]] and j["updates"]==512,"registered task")
    source=old_root(root) if arm=="refresh" else root
    table={u:prior.model(source,j,u) for u in base.AGES} if arm in policy.LEARNED else {}
    p,l=base.start(lib,name,s)
    old=old_batch(root)
    check(l.initial==old.receipt(f"train-{name}-{s}-exchange")["initial"],"private initial state")
    snapshots={}
    progress=folder/"progress.jsonl"
    start=time.perf_counter()
    with progress.open("x") as out, policy.dispatch(lib,l,arm,{a:v for a,(v,_) in table.items()}) as work:
        for u in range(1,j["updates"]+1):
            record=p.advance()[s]
            check(record["update"]==u,"PPO update")
            print(json.dumps(record,allow_nan=False),file=out)
            if u in prior.POINTS:
                out.flush()
                z=l.snapshot()
                check(all(int(a["step"])==12*u for a in z["adam"]["state"].values()),"Adam clock")
                file=folder/f"u{u}.pt"
                lib.t.save(z,file)
                snapshots[str(u)]=dict(sha256=sha(file),identity=lib.digest(z))
                print(name,s,arm,u,"complete",flush=True)
    duration=time.perf_counter()-start
    target=folder/"requests.bin"
    blob=bytes(work.pop("raw"))
    target.write_bytes(blob)
    verified=policy.audit(blob,512,s if arm=="coins" else None)
    check(verified["reassignments"]==work["changes"] and work["fine"]==65536 and
          work["steps"]==3276800 and work["selections"]==2048,"roster and simulation budget")
    # Only compare the common initial action before any trajectory has diverged.
    parent={"refresh":"exchange","coins":"random","motion":"mechanical"}.get(arm)
    if parent:
        key=f"train-{name}-{s}-{parent}"
        prior_mask=old.top/f"runs/{key}/masks.bin"
        check(sha(prior_mask)==old.receipt(key)["masks"], "old assigned set")
        check(blob[:16]==prior_mask.read_bytes()[:16],"first eight actions")
    learned=actor(lib,name,s,prior.load(lib,folder/"u512.pt",snapshots["512"]))
    results=panel(lib,name,learned,law)
    return dict(eligible=True,steps=j["updates"],work=work,initial=l.initial,train_s=duration,
                requests=sha(target),audit=verified,progress=sha(progress),points=snapshots,
                models={str(a):h for a,(_,h) in table.items()},terminal=results)


def compare(tables):
    out={}
    for name,ref in PAIRS:
        def matrix(k,i):
            return [[100*tables[k]["per_id"][s][i]/96 for s in group] for group in prior.SPLIT.values()]
        q={}
        for i,metric in enumerate(("success","unsafe")):
            a=matrix(name,i)
            b=matrix(ref,i)
            change=[tables[name]["per_id"][s][i]-tables[ref]["per_id"][s][i] for s in SEEDS]
            q[metric]=dict(**review.summary(b,a),delta=change)
        out[name+"-vs-"+ref]=q
    return out


def report(root, job):
    states={key:read(root/f"state/{key}.json")["state"] for key in job["after"]}
    results={}
    for name in prior.ROBOTS:
        keys=[k for k in states if k.startswith((f"prior-{name}-",f"train-{name}-",f"control-{name}"))]
        if not keys or not all(states[k]=="done" for k in keys):
            continue
        trials={}
        work={}
        subjects={}
        for k in keys:
            r=prior.prior_receipt(root,k)
            j=r["job"]
            if j["kind"]=="control":
                trials.update({t:{s:v for s in SEEDS} for t,v in r["controls"].items()})
                continue
            arm,s=j["arm"],j["seed"]
            check(subjects.setdefault(s,r["initial"])==r["initial"] and s not in trials.setdefault(arm,{}),
                  "same samples")
            trials[arm][s]=r["terminal"]
            if j["kind"]=="train":
                path=root/f"runs/{k}/requests.bin"
                check(sha(path)==r["requests"] and policy.audit(path.read_bytes(),512,
                      s if arm=="coins" else None)==r["audit"], "stored budget")
                work.setdefault(arm,[]).append(dict(**r["work"],train_s=r["train_s"],**r["audit"]))
        check(all(set(t)==set(SEEDS) and all(len(v)==6 for v in t.values()) for t in trials.values()) and
              set(policy.METHODS)|set(OLD)<=trials.keys(),"method or panel missing")
        original=prior.evaluate_cohort(name,trials)
        final={k:{s:v[2:] for s,v in d.items()} for k,d in trials.items()}
        with patch.object(prior,"PANELS",PANELS[2:]):
            shifted=prior.evaluate_cohort(name,final)
        check(original["additional"]==shifted["previous"],"panel order")
        scores=dict(**original,fresh=shifted["additional"])
        results[name]=dict(scores=scores,contrasts={t:compare(data) for t,data in scores.items()},work=work)
    return dict(eligible=set(states.values())=={"done"} and len(results)==2,
                results=results,counts=dict(Counter(states.values())),
                exceptions={k:s for k,s in states.items() if s!="done"},
                scope="12 paired development parents, exploratory fresh scenes and no GPU timing or qualification.")


def measure(root,folder,j):
    os.nice(12)
    kind=j["kind"]
    if kind=="source":
        h=binding(root)
        return dict(eligible=h==j["inputs"],bindings=h)
    if kind=="fit":
        with patch.object(prior,"WINDOWS",WINDOWS):
            return prior.fit(root,folder,j)
    if kind=="report":
        q=report(root,j)
        write(folder/"comparison.json",q)
        return q
    from robofidelity import cross22 as lib, platform26
    check(lib.mj.__version__=="4.2.0" and str(lib.t.__version__)=="2.8.0+cu128","CPU stack")
    lib.t.set_num_threads(1)
    law=platform26.residual()
    if kind=="control":
        return original(lib,root,j,law)
    with patch.object(lib,"Task",law):
        if kind=="guard":
            return guard(lib,root,j,lib.Task)
        if kind=="label":
            return label(lib,root,folder,j)
        if kind=="prior":
            return original(lib,root,j,lib.Task)
        check(kind=="train","job kind")
        return train(lib,root,folder,j,lib.Task)
