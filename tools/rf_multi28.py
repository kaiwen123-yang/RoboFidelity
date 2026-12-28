"""Cross-robot interventions, earlier LEAP parents and equal-price G1/Panda sampling."""
from unittest.mock import patch
from collections import Counter
from tools import rf_grip27 as grip, rf_trigger27 as trig, rf_review27 as stats
from tools.rf_pool import check,read,sha,write

HAND=("benefit","support","opposite","physical","random","periodic","high","native")
CROSS=("guarded","opposite")
AGES=(384,128)
N=32
PARENTS={"trigger27":"dc4a1c75169043295f6492e0328290b8bde4fa4adf62bee323cbe13887c00493",
         "grip27":"c27ba25ebe037784891326288f1a53a74089cd7e9461bbf0767fde7db5caf9bd"}


def design():
    plan={}
    for i,s in enumerate(trig.SEEDS):
        for robot in trig.prior.ROBOTS:
            for method in CROSS:
                plan[f"{robot}-{s}-{method}"]=dict(kind="cross",seed=s,robot=robot,group=1 if s in trig.prior.SPLIT[1] else 2,
                    arm="local8",method=method,panels=list(trig.PANELS),updates=512)
    plan["cross-report"]=dict(kind="summary",study="cross",after=list(plan))
    for age in AGES:
        joins=[]
        for idx in range(6):
            for group in grip.BLOCKS:
                s=grip.BLOCKS[group][idx]
                for order in (0,1):
                    keys=[]
                    for method in HAND if order==0 else HAND[::-1]:
                        tag=f"{age}-{s}-{order}-{method}"
                        a="benefit" if method in ("support","opposite") else method
                        p=dict(age=age,seed=s,group=group,order=order,arm=a,method=method)
                        plan["hand-"+tag]=dict(**p,kind="hand",updates=N)
                        plan["exam-"+tag]=dict(**p,kind="judge",needs=["hand-"+tag])
                        keys.append("exam-"+tag)
                    key=f"pair-{age}-{s}-{order}"
                    plan[key]=dict(kind="pair",age=age,seed=s,order=order,needs=keys)
                    joins.append(key)
        plan[f"hand-report-{age}"]=dict(kind="summary",study="hand",age=age,after=joins)
    plan["report"]=dict(kind="summary",study="all",after=[k for k,j in plan.items() if j["kind"]=="summary"])
    # Start two cross-platform PPO and four hand branches before filling the rest.
    lead=list(plan)[:2]+[k for k in plan if k.startswith("hand-384-")][:4]
    return {k:dict(plan[k],cpu=True,python="py42") for k in dict.fromkeys([*lead,*plan])}


def jobs(root):
    for src,h in PARENTS.items():
        b=root.parent/src
        check(sha(b/"plan.json")==h==read(b/"lanes-complete.json")["plan"] and
              set(read(b/"lanes-complete.json")["states"].values())=={"done"},"prior development")
    out=design()
    refs={(v["age"],v["seed"]):v for v in grip.jobs(root).values() if v["kind"]=="label"}
    for j in out.values():
        if j["kind"]=="hand":
            ref=refs[j["age"],j["seed"]]
            j.update(parent=ref["parent"],actor=ref["actor"])
    trig.binding(root)
    return out


def signed_rank(x,fit,sign):
    z=original_rank(x,fit)
    support=1.-x[:,13].double()
    slip=x[:,4].double().clamp(0,1)
    z[:,1]=(z[:,1]-z[:,1].mean())/z[:,1].std().clamp_min(1e-10)+sign*(support+slip)
    return z


original_rank=grip.g.rank


def hand(root,folder,j):
    old_fit=grip.fitted
    def fitted(_,job):
        name=f"fit-{job['age']}-{job['group']}"
        return old_fit(root.parent/"grip27",dict(job,needs=[name]))
    method=j["method"]
    rank=(lambda x,m:signed_rank(x,m,1 if method=="support" else -1)) if method in ("support","opposite") else original_rank
    with patch.object(grip,"UPDATES",N),patch.object(grip,"fitted",fitted),patch.object(grip.g,"rank",rank):
        return grip.train(root,folder,j)


def compare(root,j):
    paired={}
    common=set()
    for key in j["needs"]:
        q=read(root/f"receipts/{key}.json")
        t=read(root/("receipts/"+q["job"]["needs"][0]+".json"))
        name=t["job"]["method"]
        check(name==q["job"]["method"] and t["weights"]==q["weights"] and
              all(j[k]==t["job"][k]==q["job"][k] for k in ("seed","order","age")),"hand identity")
        common.add((t["job"]["parent"],tuple((u["noise"],u["order"]) for u in t["progress"])))
        paired[name]=[sum(row[k] for row in q["scores"]) for k in ("success","drop","limit")]
        steps=sum(u["substeps"] for u in t["progress"])
        check(steps==N*32*({"native":1024*50,"high":1024*25}.get(name,256*55)),"physical steps")
    check(len(common)==1 and set(paired)==set(HAND),"hand pairs")
    return dict(eligible=True,paired=paired)


def adjust(sign,method,robot,seed,update,tick,observation,action,fit):
    import numpy as np
    check(method=="local8" and tick in (0,8,16,24),"local choice")
    features,_=trig.base.prediction_input(robot,observation,action)
    rank=trig.base.predict(fit,features)[:,1]
    b=trig.policy.boundary(robot,observation.detach().double().numpy())
    def scale(x):
        return (x-x.mean())/max(float(x.std()),1.e-10)
    score=scale(rank)+sign*scale(b)
    check(score.shape==(16,) and np.isfinite(score).all(),"private input")
    mask=np.zeros(16,dtype=bool)
    mask[np.argsort(-score,kind="stable")[:4]]=True
    return mask


def cross(root,folder,j):
    from functools import partial
    from robofidelity import cross22 as lib,platform26
    lib.t.set_num_threads(1)
    model=trig.prior.model
    def prior(_,job,age):
        return model(root.parent/"trigger27",job,age)
    law=platform26.residual()
    sign=1 if j["method"]=="guarded" else -1
    with patch.object(trig.prior,"model",prior), patch.object(lib,"Task",law), \
         patch.object(trig.policy,"choose",partial(adjust,sign)):
        r=trig.train(lib,root,folder,j,law)
    outcomes={}
    for method in ("local8","coins","warning",j["method"]):
        v=r if method==j["method"] else trig.prior.prior_receipt(root.parent/"trigger27",f"train-{j['robot']}-{j['seed']}-{method}")
        check(v["initial"]==r["initial"] and [x["strength"] for x in v["terminal"]]==
              [x["strength"] for x in r["terminal"]],"matched trials")
        outcomes[method]=[trig.prior.collapse(j["robot"],v["terminal"][i:i+2])[0] for i in (0,2,4)]
    return dict(**r,scores=outcomes)


def summarize(rows,study):
    out={}
    if study=="cross":
        for robot in trig.prior.ROBOTS:
            for method in CROSS:
                for ref in ("local8","coins","warning"):
                    def get(arm,field):
                        return [[100*rows[f"{robot}-{s}-{method}"]["scores"][arm][2][field]/96 for s in g]
                                for g in trig.prior.SPLIT.values()]
                    out[f"{robot}-{method}-{ref}"]={field:stats.summary(get(ref,field),get(method,field))
                                                   for field in ("success","unsafe")}
    elif study=="hand":
        match={(r["job"]["seed"],r["job"]["order"]):r["paired"] for r in rows.values()}
        def get(arm,i):
            return [[sum(match[s,o][arm][i] for o in (0,1))*50/64 for s in g] for g in grip.BLOCKS.values()]
        for ref in HAND:
            out["support-"+ref]=[stats.summary(get(ref,i),get("support",i)) for i in range(3)]
    else:
        out={k:r["contrasts"] for k,r in rows.items()}
    return out


def measure(root,folder,job):
    kind=job["kind"]
    if kind=="cross":
        return cross(root,folder,job)
    if kind=="hand":
        return hand(root,folder,job)
    if kind=="judge":
        return grip.judge(root,job)
    if kind=="pair":
        return compare(root,job)
    states={k:read(root/f"state/{k}.json")["state"] for k in job["after"]}
    rows={k:read(root/f"receipts/{k}.json") for k,v in states.items() if v=="done"}
    h=sha(root/"plan.json")
    check(all(r["plan"]==h and r["id"]==k for k,r in rows.items()),"receipt")
    ok=len(rows)==len(states)
    r=dict(eligible=ok,counts=dict(Counter(states.values())),missing=[k for k in states if k not in rows],
           contrasts=summarize(rows,job["study"]) if ok else {})
    write(folder/"comparison.json",r)
    return r
