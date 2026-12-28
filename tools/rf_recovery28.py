"""After multi28 frees six CPU slots, swap the order of equal blocks without resetting physics."""
from collections import Counter
from unittest.mock import patch
from tools import rf_cause28 as cause, rf_review27 as stats
from tools.rf_pool import check,sha,read,write

AGES=(320,384,192)
SWITCH={"fixed-high":("fixed","high"),"high-fixed":("high","fixed"),
        "margin-high":("margin","high"),"high-margin":("high","margin")}
WANTED={"cause28":"12d9416ed0f24f8b7c990c4d8348fbcc0b292b77525f6a03f0c4597fa22f97d6",
        "multi28":"d5d1ff87087234294f856d4fc522614fe5c67582b6a2ffe12de46779f53175d0"}


def wait(name):
    return [f"../{name}/lanes-complete.json#plan","==",WANTED[name]]


def design(parent):
    tasks={"build-py40":dict(kind="build",python="py40",cpu=True,hold=wait("multi28"))}
    for age in AGES:
        for seed in cause.SEEDS:
            for order in (0,1):
                for label,(first,second) in SWITCH.items():
                    k=f"run-{age}-{seed}-{order}-{first}"
                    j=parent[k]
                    check(j["updates"]==64 and j["arm"]==first,"prefix")
                    tasks[k+"-"+second]=dict(j,kind="switch",start_key=k,second=second,label=label)
    tasks["report"]=dict(kind="report",python="py40",cpu=True,after=list(tasks),hold=wait("cause28"))
    return tasks


def jobs(root):
    for name,digest in WANTED.items():
        check(sha(root.parent/name/"plan.json")==digest,"source plan")
    return design(read(root.parent/"cause28/plan.json")["jobs"])


def summarize(root,job):
    src=root.parent/"cause28"
    old=read(src/"lanes-complete.json")
    check(old["plan"]==WANTED["cause28"]==sha(src/"plan.json"),"causal references")
    states={k:read(root/f"state/{k}.json")["state"] for k in job["after"]}
    comparisons={}
    missing=[k for k,s in states.items() if s!="done"]
    h=sha(root/"plan.json")
    def load(base,k,digest):
        r=read(base/f"receipts/{k}.json")
        f=base/f"runs/{k}/progress.json"
        check(r["plan"]==digest and r["id"]==k and r["progress"]==sha(f),"receipt")
        return r,read(f)
    for key,state in states.items():
        if state!="done" or key=="build-py40":
            continue
        r,trace=load(root,key,h)
        j=r["job"]
        k=j["start_key"]
        if old["states"][k]!="done":
            missing.append(k)
            continue
        ref,other=load(src,k,WANTED["cause28"])
        fields=("actor","mask","noise","order","substeps","newton")
        if not (len(trace)==len(other)==64 and r["initial"]==ref["initial"] and
                r["panels"]["32"]["score"]==ref["panels"]["32"]["score"] and
                all(x[field]==y[field] for i,(x,y) in enumerate(zip(trace,other))
                    for field in (fields if i<32 else ("noise","order")))):
            missing.append("drift-"+key)
            continue
        check(r["substeps"]==32*(1638400+655360),"equal work")
        for name,z in ((j["label"],r),(j["arm"],ref)):
            comparisons[j["age"],j["seed"],j["order"],name]=z["panels"]["64"]["score"]
    out={}
    if not missing:
        for a in AGES:
            for test,control in (("fixed-high","high-fixed"),("margin-high","high-margin"),
                                 ("margin-high","fixed-high"),("high-margin","high-fixed"),
                                 ("fixed-high","fixed"),("margin-high","margin"),("margin-high","high")):
                def measure(arm,k,n):
                    return [[sum(comparisons[a,s,o,arm][k] for o in (0,1))*50/n for s in cause.SEEDS]]
                out[f"{a}-{test}-vs-{control}"]={key:stats.summary(measure(control,key,n),measure(test,key,n))
                                            for key,n in (("strict",60),("fall",72),("joint_limit",72))}
    return dict(eligible=not missing,issues=missing,states=dict(Counter(states.values())),contrasts=out)


def measure(root,folder,job):
    if job["kind"]=="build":
        return cause.measure(root,folder,job)
    if job["kind"]=="report":
        z=summarize(root,job)
        write(folder/"comparison.json",z)
        return z
    fn=cause.advance
    used=[]
    def advance(t,net,env,z,coin,hi,lo,arm,models,age):
        method=SWITCH[job["label"]][len(used)//32]
        used.append(method)
        return fn(t,net,env,z,coin,hi,lo,method,models,age)
    with patch.object(cause,"advance",advance):
        rec=cause.run(root,folder,job)
    check(used==[job["arm"]]*32+[job["second"]]*32 and rec["substeps"]==73400320,"switch")
    return rec
