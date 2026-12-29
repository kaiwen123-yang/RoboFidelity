"""A second independent 512-update run and eight judges for eligible 4.0 conditions."""
from pathlib import Path
from tools import rf_confirm29 as first
from tools.rf_drift29 import receipt
from tools.rf_pool import check,read,write,sha

ROOT=Path(__file__).resolve().parents[1]
PRIOR=read(ROOT/"data/review29/confirm29.json")["plan"]
ARMS=("legacy","restored","rowcone")


def design():
    old=first.design()
    jobs={"compile":dict(kind="source",cpu=True,hold=["../confirm29/lanes-complete.json#plan","==",PRIOR])}
    for arm in ARMS:
        jobs["allow-"+arm]=dict(kind="permit",config=arm,cpu=True,needs=["compile"])
    for b in (1,2):
        for arm in (list(ARMS) if b==1 else list(ARMS)[::-1]):
            name=f"p{b}-{arm}"
            jobs[name]=old[name]
    for arm in ARMS:
        jobs["gate-"+arm]=old["gate-"+arm]
    # Reverse full cohort order while retaining the exact original private training and evaluation protocols.
    prev=[]
    for arm in ARMS[::-1]:
        jobs[arm]=dict(old[arm],after=prev)
        for k in old[arm+"-report"]["needs"][1:]:
            jobs[k]=old[k]
        jobs[arm+"-report"]=old[arm+"-report"]
        jobs["check-"+arm]=dict(kind="compare",cpu=True,config=arm,needs=[arm+"-report"])
        prev=["check-"+arm]
    jobs["report"]=dict(kind="summary",cpu=True,after=list(jobs))
    return jobs


def jobs(root):
    first.jobs(root)
    src=root.parent/"confirm29"
    check(sha(src/"plan.json")==PRIOR,"original 4.0 schedule")
    for f in ("tools/rf_confirm29.py","tools/rf_device28.py","tools/rf_budget27.py",
              "tools/rf_full27.py","tools/rf_rescue29.py","robofidelity/graph26.py"):
        check(sha(src/"repo"/f)==sha(ROOT/f),"4.0 source drift")
    return design()


def compare(a,b,key,other):
    r,s=receipt(a,key),receipt(b,other)
    check(r["job"]["seeds"]==s["job"]["seeds"] and r["job"]["updates"]==s["job"]["updates"]==512,"full")
    result=first.dev.b.compare(a/"runs"/key,r,b/"runs"/other,s)
    trials=[]
    for u in first.dev.POINTS:
        def panel(root,id_):
            name=f"{id_}-u{u}"
            f=root/"runs"/name/"scores-rows.json"
            check(sha(f)==receipt(root,name)["raw"],"judge identity")
            raw=read(f)
            check(len(raw["rows"])==72,"panel count")
            return raw["matrix"],[{q:v for q,v in row.items() if q not in ("checkpoint","method")}
                                  for row in raw["rows"]]
        x,y=panel(a,key),panel(b,other)
        check(x[0]==y[0],"cases")
        for l,m in zip(x[1],y[1],strict=True):
            if l!=m:
                trials.append((u,l["seed"],l["panel"]))
    end1=receipt(a,key+"-report")
    end2=receipt(b,other+"-report")
    def counts(end):
        return {s:(r["strict"],r["fall"],r["qualified"]) for s,r in end["final"].items()}
    eq=end1["history"]==end2["history"] and counts(end1)==counts(end2)
    return dict(eligible=result["eligible"] and eq and not trials,trace=result,
                same_verdict=eq,panels=576,different=len(trials),first_panel=trials[:1],
                t6=[end1["t6"],end2["t6"]],formal_speedup=None)


def measure(root,folder,job):
    kind=job["kind"]
    old=root.parent/"confirm29"
    if kind=="permit":
        z=read(old/"lanes-complete.json")
        check(sha(old/"plan.json")==z["plan"]==PRIOR,"signed upstream")
        key=job["config"]+"-report"
        if z["states"][key]!="done":
            return dict(eligible=False,reason=z["states"][key])
        r=receipt(old,key)
        return dict(eligible=r["screen"]["repeatable"],prior=sha(old/f"receipts/{key}.json"))
    if kind=="compare":
        r=compare(root,old,job["config"],job["config"])
        write(folder/"comparison.json",r)
        return r
    if kind=="summary":
        st={k:read(root/f"state/{k}.json")["state"] for k in job["after"]}
        tested={a:read(root/f"receipts/check-{a}.json") for a in ARMS if st["check-"+a] in ("done","negative")}
        check(all(x["plan"]==sha(root/"plan.json") for x in tested.values()),"repeat summary")
        r=dict(eligible=all(x=="done" for x in st.values()),states=st,repeated=tested,formal_speedup=None)
        write(folder/"comparison.json",r)
        return r
    return first.measure(root,folder,job)
