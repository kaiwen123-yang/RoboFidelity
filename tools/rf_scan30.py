"""Read-only prior evidence and identity-excluded warning calibration, no simulation."""
from pathlib import Path

from tools import rf_alarm29 as base,rf_replay29 as replay,rf_wide_eval
from tools.rf_drift29 import receipt
from tools.rf_pool import check,read,write,sha
from robofidelity import guard30 as policy

ROOT=Path(__file__).resolve().parents[1]
IDS=base.IDS
INPUTS=("rescue29","timing29","rank29","confirm29","watch29")


def prior(name):
    return read(ROOT/f"data/review29/{name}.json")["plan"]


def design():
    return {"forecast":dict(kind="fit",cpu=True),
            "verify":dict(kind="audit",cpu=True),
            "report":dict(kind="summary",cpu=True,after=["forecast","verify"])}


def jobs(root):
    for name in INPUTS:
        base.external(root.parent/name,prior(name))
    return design()


def source(root,name):
    top=base.external(root.parent/name,prior(name))
    ledger=read(top/"upload/verified.json")
    check(ledger["plan"]==prior(name) and ledger["members"]==sha(top/"upload/members.json"),"ledger")
    return top


def sample(seed,name,u,history,results):
    now,future=results[u][seed],results[u+64][seed]
    return dict(seed=seed,arm=name,u=u,x=policy.history(history[:u]),y=policy.targets(now,future))


def training(root,folder):
    d=source(root,"watch29")
    rows=[]
    cost={}
    for k in ("control","plain"):
        r=receipt(d,k)
        score=receipt(d,k+"-report")
        check(score["screen"]["repeatable"],"unstable initial profile")
        cost[k]=score["wall_s"]
        log=base.telemetry(d,k)["history"]
        tr=base.DEV.relay.tracefile(d/"runs"/k,r)
        marks={u:base.rates(base.rows(d,k,u)) for u in (*policy.CUTS,512)}
        for s in IDS:
            v=log[str(s)]
            check(len(v)==512 and all(base.hash_log(x)==row["metrics"]
                for x,row in zip(v,tr[str(s)],strict=True)),"private record")
            rows.extend(sample(s,k,u,v,marks) for u in policy.CUTS)
    models=policy.train(rows,IDS)
    write(folder/"models.json",models)
    stats={k:policy.metrics([a for a in rows if a["arm"]==k],models) for k in cost}
    write(folder/"comparison.json",stats)
    return dict(eligible=True,models=sha(folder/"models.json"),comparison=sha(folder/"comparison.json"),
                rows=len(rows),individuals=len(IDS),source_plan=prior("watch29"),source_wall_s=cost,
                diagnostics=stats,formal_speedup=None)


def aligned(a,b):
    return {f:v for f,v in a.items() if f not in ("method","checkpoint")}=={
            f:v for f,v in b.items() if f not in ("method","checkpoint")}


def prefix(root,k,ref,other,u):
    a,b=receipt(root,k),receipt(ref,other)
    left,right=[base.DEV.relay.tracefile(d/"runs"/arm,r) for d,arm,r in ((root,k,a),(ref,other,b))]
    check(left.keys()==right.keys()==set(map(str,IDS)) and a["initial"]==b["initial"],"same cohort")
    diffs=[s for s in left if left[s][:u]!=right[s][:u] or len(left[s])!=512 or len(right[s])!=512
           or any(x["rng"]!=y["rng"] for x,y in zip(left[s],right[s],strict=True))]
    exams=[]
    for i in base.DEV.POINTS:
        if i>u:
            break
        x,y=base.rows(root,k,i),base.rows(ref,other,i)
        exams.extend((s,i) for s in IDS if not aligned(x[s],y[s]) or any(
            a["snapshots"][str(s)][str(i)][f]!=b["snapshots"][str(s)][str(i)][f]
            for f in ("identity","actor")))
    return dict(eligible=not (diffs or exams),updates=u,trace_ids=diffs,first_exam=exams[:1],reference=ref.name+"/"+other)


def audit(root,folder):
    table={}
    proof={}
    for name in INPUTS:
        d=source(root,name)
        proof[name]=dict(plan=prior(name),asset=read(d/"upload/verified.json")["id"])
        for k,j in read(d/"plan.json")["jobs"].items():
            if j["kind"]!="train" or read(d/"lanes-complete.json")["states"][k+"-report"]!="done":
                continue
            tr=receipt(d,k)
            end=receipt(d,k+"-report")
            calc=base.DEV.full.report(d,end["job"])
            check(calc["history"]==end["history"] and calc["t6"]==end["t6"] and tr["exact_prefix"],"timeline")
            z={v:end[v] for v in ("n","retained","wall_s","t6","train_s","judge_s","history")}
            z.update({f:sum(q[f] for q in calc["final"].values())
                      for f in ("strict","fall","warnings","nonfinite","joint_limit")})
            check(all(z[f]==end["screen"][f] for f in z),"screen")
            z["evidence"]=[]
            for u in base.DEV.POINTS:
                key=f"{k}-u{u}"
                f=d/f"runs/{key}/scores-rows.json"
                r=receipt(d,key)
                check(sha(f)==r["raw"] and rf_wide_eval.reduce(read(f))==r["rows"],"native rows")
                for q in r["rows"]:
                    snap=tr["snapshots"][str(q["seed"])][str(u)]
                    check(q["actor"]==snap["actor"] and q["checkpoint"]==snap["sha256"],"actor")
                z["evidence"].append(r["raw"])
            f=d/"runs"/k/"trace.json"
            check(sha(f)==tr["trace"],"trace")
            calls=read(f)["costs"]
            if calls:
                z["replays"]={tag:sum(q["tier"][tier]["requested"] for q in calls)
                              for tier,tag in (("10","fine"),("2","coarse"))}
                check(sum(z["replays"].values())==tr["replays"],"requests")
                z["limit_flags"]=sum(q["reasons"]["4"] for q in calls)
            table[name+"/"+k]=z
    d=root.parent/"confirm29"
    matches={a+"-"+b:replay.compare(d,d,a,b) for a,b in (("legacy","restored"),("restored","rowcone"))}
    d=root.parent/"rescue29"
    match=prefix(d,"control",d,"tail512",448)
    check(match["eligible"],"counterfactual origin")
    lower,upper=[receipt(root.parent/"rescue29",k+"-report")["screen"]["by_id"] for k in ("control","tail512")]
    budget=read(ROOT/"data/review28/v24.json")["cases"]["B1"]["control"]["fall"]
    limit=policy.envelope(lower,upper,budget)
    record=dict(eligible=True,price_prefix=match,price_bound=limit,observed=table,ledger=proof,cross_configuration=matches,formal_speedup=None)
    write(folder/"comparison.json",record)
    return record


def measure(root,folder,job):
    if job["kind"]=="fit":
        return training(root,folder)
    if job["kind"]=="audit":
        return audit(root,folder)
    states={k:read(root/f"state/{k}.json")["state"] for k in job["after"]}
    r=dict(eligible=all(s=="done" for s in states.values()),states=states,formal_speedup=None)
    write(folder/"comparison.json",r)
    return r
