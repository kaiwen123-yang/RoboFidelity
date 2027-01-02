"""Price the real one-tick counterfactual on D54. No shadow experience enters PPO."""
from __future__ import annotations
from pathlib import Path

from tools import rf_online02 as run
from tools.rf_drift29 import receipt
from tools.rf_pool import read,write,check,sha
from robofidelity import twin02 as twin

ROOT=Path(__file__).resolve().parents[1]
ARMS=tuple(twin.RULES)


def design(source,peer):
    p={"compile":dict(kind="kernel",cpu=True,cohort=1,parent="roster02",reference=source,
                      peer=dict(batch="tempo02",plan=peer),
                      hold=["../roster02/lanes-complete.json#plan","==",source])}
    def spec(k,n):
        return dict(kind="pilot" if n==12 else "train",config=k,python="py42",
                    arm="priced",layout="direct",interval=8,cohort=1,updates=n,
                    rule=twin.RULES[k],route="seven-small",seeds=list(run.control.NEW[1]),
                    needs=["compile"])
    for i,arms in ((1,ARMS),(2,ARMS[::-1])):
        for k in arms:
            p[f"p{i}-{k}"]=spec(k,12)
    for k in ARMS:
        p["gate-"+k]=dict(kind="gate",config=k,cpu=True,needs=[f"p1-{k}",f"p2-{k}"])
    after=[]
    for k in ARMS:
        z=spec(k,512)
        z["needs"].append("gate-"+k)
        if k!="neutral":
            z["needs"].append("neutral-report")
        z["after"]=after
        p[k]=z
        tests=[]
        for u in run.STEPS:
            name=f"{k}-u{u}"
            p[name]=dict(kind="judge",cohort=1,python="py40",source=k,step=u,needs=[k])
            tests.append(name)
        p[k+"-report"]=dict(kind="outcome",source=k,cpu=True,needs=[k,*tests])
        after=[k+"-report"]
    p["report"]=dict(kind="summary",cpu=True,after=list(p))
    return p


def jobs(root):
    peer=root.parent/"tempo02"
    for k in ("tools/rf_wide.py","tools/rf_online02.py","robofidelity/roll02.py",
              "robofidelity/credit02.py","scripts/p06/support.py","scripts/p07/objectives.py"):
        check(sha(peer/"repo"/k)==sha(ROOT/k),"reference change")
    def fp(d):
        r=read(d/"registration.json")
        check(r["plan"]==sha(d/"plan.json"),"reference binding")
        return r["plan"]
    return design(fp(root.parent/"roster02"),fp(peer))


def unchanged(root,key,peer,control):
    # A diagnostic estimate changes by design. The request, PPO and all channels may not.
    def record(d,k):
        r=receipt(d,k)
        rows=run.b.relay.tracefile(d/"runs"/k,r)
        trace={}
        for seed,group in rows.items():
            check(all("allocation_state" in row for row in group),"missing selector trace")
            trace[seed]=[{f:v for f,v in row.items() if f!="allocation_state"} for row in group]
        return r,trace
    a,x=record(root,key)
    b,y=record(peer,control)
    first=run.b.relay.mismatch(x,y)
    check(a["initial"]==b["initial"] and a["high"]==b["high"] and
          a["decisions"]==b["decisions"],"aligned control")
    changed=[[s,u] for s,row in a["snapshots"].items() for u,pt in row.items()
             if any(pt[f]!=b["snapshots"][s][u][f] for f in ("identity","actor"))]
    return dict(eligible=first is None and not changed,first=first,changed=changed)


def measure(root,folder,j):
    k=j["kind"]
    if k in ("kernel","judge"):
        return run.measure(root,folder,j)
    if k in ("pilot","train"):
        with twin.Twin(j["config"]).install() as diag:
            r=run.train(root,folder,j)
        summary=diag.summarize(j["updates"],j["interval"])
        write(folder/"probe.json",summary)
        return dict(**r,probe_sha=sha(folder/"probe.json"),extra_steps=summary["extra_substeps"],
                    probe_fallback=summary["replays"],probe_issues=summary["warnings"],
                    probe_device_s=summary["device_s"])
    if k=="gate":
        a,b=j["needs"]
        x=run.match(root,a,root,b)
        if j["config"]=="neutral":
            c=unchanged(root,a,run.peer(root,receipt(root,"compile")),"p1-random")
            x.update(eligible=x["eligible"] and c["eligible"],training_unaffected=c)
        return x
    if k=="outcome":
        r=run.outcome(root,j)
        key=j["source"]
        tr=receipt(root,key)
        check(sha(root/"runs"/key/"probe.json")==tr["probe_sha"] and
              tr["extra_steps"]*128==tr["requested_steps"],"probe workload")
        r.update(extra_substeps=tr["extra_steps"],probe_device_s=tr["probe_device_s"],
                 probe_fallback=tr["probe_fallback"],probe_issues=tr["probe_issues"])
        if key=="neutral":
            ref=run.peer(root,receipt(root,"compile"))
            same=unchanged(root,key,ref,"random")
            diff=[]
            for u in run.STEPS:
                a,b=run.raw(root,key,u),run.raw(ref,"random",u)
                check(a.keys()==b.keys(),"panel keys")
                diff.extend((u,*q) for q in a if a[q]!=b[q])
            r.update(eligible=r["eligible"] and same["eligible"] and not diff,
                     training_unaffected=same,changed=diff)
    else:
        check(k=="summary","job")
        st={name:read(root/f"state/{name}.json")["state"] for name in j["after"]}
        passed={a:receipt(root,a+"-report") for a in ARMS if st[a+"-report"]=="done"}
        rows={a:{name:r[name] for name in ("control","n","retained","online_with_setup","with_validation_s",
               "wall_s","train_s","judge_s","probe_device_s","extra_substeps","probe_fallback","probe_issues")}
              for a,r in passed.items()}
        pairs={a+"-vs-"+c:run.paired(passed[a],passed[c]) for a in ("paired","guarded") if a in passed
               for c in passed if a!=c}
        r=dict(eligible=len(passed)==len(ARMS),states=st,methods=rows,paired=pairs,formal_speedup=None)
    write(folder/"comparison.json",r)
    return r
