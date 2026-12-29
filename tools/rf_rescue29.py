"""D54 quality recovery: from-scratch, direct 24 learners, eight original independent exams."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import math

from robofidelity import restore29 as rules
from tools import rf_device28 as dev, rf_review27 as stats
from tools.rf_pool import check,read,sha,write
from tools.rf_drift29 import receipt

ROOT=Path(__file__).resolve().parents[1]
OLD="099e691a34baa2cc9154e226e0542bfd17d6af12b09c982fd8a10493f4dbe320"
SETS={"rescue29":("control","tail256","insured","tail512","tight"),
      "timing29":("late","front","middle","spread"),
      "rank29":rules.MATCHED}
REFERENCES={"rescue29":"control","timing29":"front","rank29":"uniform"}


def design(name):
    configs=SETS[name]
    pilot=(*configs,"exercise") if name=="rescue29" else configs
    jobs={"compile":dict(kind="source",cpu=True)}
    def learn(key,n):
        return dict(kind="train" if n==512 else "pilot",config=key,arm="priced",python="py42",
                    route="strict-small" if key=="tight" else "seven-small",layout="direct",
                    seeds=list(dev.IDS),updates=n,needs=["compile"])
    for i,order in enumerate((pilot,pilot[::-1]),1):
        for k in order:
            jobs[f"p{i}-{k}"]=learn(k,12)
    for k in pilot:
        jobs["gate-"+k]=dict(kind="gate",config=k,cpu=True,needs=["p1-"+k,"p2-"+k])
    previous=None
    for k in configs:
        tr=learn(k,512)
        tr["needs"].append("gate-"+k)
        if k=="tail512":
            tr["needs"].append("gate-exercise")
        tr["after"]=[previous] if previous else []
        jobs[k]=tr
        exams=[]
        for u in dev.POINTS:
            key=f"{k}-u{u}"
            jobs[key]=dict(kind="judge",source=k,python="py40",step=u,needs=[k])
            exams.append(key)
        previous=k+"-report"
        jobs[previous]=dict(kind="outcome",source=k,cpu=True,needs=[k,*exams])
    jobs["report"]=dict(kind="summary",cpu=True,after=list(jobs))
    return jobs


def historical(root):
    d=root.parent/"layout28"
    reg=read(ROOT/"data/review28/layout28.json")
    check(reg["plan"]==OLD==sha(d/"plan.json")==read(d/"lanes-complete.json")["plan"],"old registration")
    return d


def jobs(root):
    dev.full.jobs(root)
    historical(root)
    return design(root.name)


def train(root,folder,j):
    arm=j["config"]
    source=receipt(root,"compile")
    check(source["binary"]==sha(root/"runs/compile/guarded.so"),"protected solver")
    table=dev.b.decode(source)
    # Keep the registered algorithm intact for the control.
    cls=rules.Base if arm=="control" else rules.policy_class(arm)
    with patch.object(dev.policy,"Demand",cls):
        r=dev.b.train(root,folder,j,layout=j["layout"],route=j["route"],table=table)
    check(r["trace"]==sha(folder/"trace.json"),"private traces")
    trace=read(folder/"trace.json")
    hist=Counter()
    for u,row in enumerate(trace["costs"]):
        counts=row["quota"]
        check(len(counts)==24 and row["high"]==32*sum(counts),"logged cost")
        raw=row.get("proposed",counts)
        check(all(k in (64,128,256) for k in raw) and
              counts==[rules.size(arm,u,k) for k in raw],"logged coverage")
        hist.update(counts)
    check(len(trace["costs"])==j["updates"] and
          sum(k*n*32 for k,n in hist.items())==r["high"],"all private requests")
    if arm in rules.MATCHED:
        check(r["high"]==r["work"]//4,"128 each")
    if arm in rules.WINDOWS and j["updates"]==512:
        check(hist=={128:448*24,256:64*24},"equal timing intervention")
    meta=read(folder/"physics.json")
    meta.update(method=arm,base="priced",allocator="restore29",precision_histogram=dict(hist),
                solver=j["route"],positions_are_kernel_lanes=True)
    write(folder/"physics.json",meta)
    r.update(physics=sha(folder/"physics.json"),calibration=source["costs"],distribution=dict(hist))
    if j["kind"]=="train":
        early={s:rows[:12] for s,rows in trace["trajectory"].items()}
        diff=[]
        for i in (1,2):
            k=f"p{i}-{arm}"
            diff.append(dev.relay.mismatch(dev.relay.tracefile(root/"runs"/k,receipt(root,k)),early))
        r.update(exact_prefix=not any(diff),pilot_first=diff)
    return r


def gate(root,j):
    a,b=j["needs"]
    out=dev.b.compare(root/"runs"/a,receipt(root,a),root/"runs"/b,receipt(root,b))
    if j["config"]=="control":
        d=historical(root)
        other="p1-price-direct"
        prev=dev.b.compare(root/"runs"/a,receipt(root,a),d/"runs"/other,receipt(d,other))
        out["historical"]=prev
        out["eligible"]=out["eligible"] and prev["eligible"]
    return out


def assess(row,ref,budget):
    # Only the six-policy wall time is comparable. Charge deployment calibration separately.
    q=dev.quality(ref,row)
    target=budget/10
    t=row["t6"]
    qualified=t is not None and not q["failed"]
    q.update(strict_shortfall=max(0,math.ceil(ref["strict"]-.02*23040)-row["strict"]),
             excess_falls=max(0,row["fall"]-ref["fall"]),time_budget_s=target,
             headroom_s=target-t if t is not None else None,
             within_time=t is not None and t<=target,
             quality_and_time_screen=qualified and t<=target,
             conditional_ratio=budget/t if qualified else None)
    return q


def outcome(root,job):
    r=dev.full.report(root,job)
    tr=receipt(root,job["source"])
    refs=read(ROOT/"data/review28/v24.json")["cases"]
    row={k:r[k] for k in ("n","retained","t6","wall_s","train_s","judge_s","history","high","work")}
    for key in ("strict","fall","warnings","joint_limit","nonfinite"):
        row[key]=sum(v[key] for v in r["final"].values())
    raw=root/"runs"/job["source"]/"trace.json"
    check(sha(raw)==tr["trace"],"frozen counts")
    actual=dict(Counter(str(v) for c in read(raw)["costs"] for v in c["quota"]))
    check(len(r["final"])==24 and sum(actual.values())==512*24 and
          sum(int(k)*n*32 for k,n in actual.items())==r["high"],"verified final workload")
    if root.name in SETS:
        check(actual==tr["distribution"],"roster histogram")
    row.update(by_id={str(i):[v["strict"],v["fall"]] for i,v in r["final"].items()},
               distribution=actual)
    prior=refs["B1"]
    ref=dict(**prior["control"],n=prior["n"],t6=prior["t6"])
    row["versus_B1"]=assess(row,ref,refs["B0"]["t6"])
    if job["source"]=="control":
        d=historical(root)
        past=receipt(d,"price-direct")
        test=dev.b.compare(root/"runs"/job["source"],tr,d/"runs/price-direct",past)
        check(row["by_id"]==refs["joint"]["by_id"] or not test["eligible"],"exact repeat but changed judge")
        r["eligible"]=r["eligible"] and test["eligible"]
        row["long_repeat"]=test
    row["repeatable"]=r["eligible"]
    if not r["eligible"]:
        row["versus_B1"].update(quality_and_time_screen=False,conditional_ratio=None)
    return dict(**r,screen=row)


def contrast(x,y):
    out={}
    for i,(k,n) in enumerate((("strict_pp",960),("fall_pp",1152))):
        def by_id(z):
            return [[z["by_id"][str(s)][i]*100/n for s in dev.IDS]]
        out[k]=stats.summary(by_id(y),by_id(x))
    return out


def summary(root,j):
    status={k:read(root/f"state/{k}.json")["state"] for k in j["after"]}
    reports={}
    for key in SETS[root.name]:
        name=key+"-report"
        if status[name] not in ("done","negative"):
            continue
        r=read(root/f"receipts/{name}.json")
        check(r["plan"]==sha(root/"plan.json") and r["id"]==name and
              r["eligible"]==(status[name]=="done"),"outcome binding")
        reports[key]=r["screen"]
    ref=REFERENCES[root.name]
    contrasts={}
    if ref in reports and reports[ref]["repeatable"]:
        for k,v in reports.items():
            if k!=ref and v["repeatable"]:
                contrasts[k]=contrast(v,reports[ref])
    return dict(eligible=all(s=="done" for s in status.values()),status=status,measured=reports,
                reference=ref,paired=contrasts,formal_speedup=None,
                scope="One development cohort. Reused calibration, unfrozen B2. No formal speed claim.")


def measure(root,folder,job):
    kind=job["kind"]
    if kind=="source":
        r=dev.measure(root,folder,job)
        old=receipt(historical(root),"compile")
        check(all(r[k]==old[k] for k in ("binary","data","costs")),"fixed calibration")
        return r
    if kind in ("train","pilot"):
        return train(root,folder,job)
    if kind=="gate":
        return gate(root,job)
    if kind=="judge":
        return dev.full.judge(root,folder,job)
    if kind=="outcome":
        r=outcome(root,job)
        write(folder/"comparison.json",r["screen"])
        return r
    check(kind=="summary","unknown task")
    r=summary(root,job)
    write(folder/"comparison.json",r)
    return r
