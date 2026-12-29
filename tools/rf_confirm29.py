"""Put the original V3 numerical hooks into the new learner. Keep the 4.0/4.2 comparison developmental."""
from pathlib import Path
from tools import rf_drift29 as drift,rf_origin29 as origin,rf_rescue29 as restore
from tools.rf_pool import read,write,check,sha

dev=drift.dev
ROOT=Path(__file__).resolve().parents[1]
DETAIL="3668cc527d9849c724c935eb05a1643e478f993d346e0d263a5877666c8d46a7"
# V3 starts from the library default without the later built-in constraint-order flag.
# The other four use the exact flag from the new pipeline.
ARMS={"legacy":("111",0),"restored":("111",2),"rowcone":("110",2),"reductions":("011",2),"cone":("010",2)}


def design():
    p={"compile":dict(kind="source",cpu=True,hold=["../detail29/lanes-complete.json#plan","==",DETAIL])}
    def training(k,n):
        mode,bits=ARMS[k]
        return dict(kind="pilot" if n==12 else "train",config=k,python="py40",seeds=list(dev.IDS),
                    path="stock40",layout="direct",rule="high",updates=n,bits=bits,mode=mode,
                    needs=["compile","allow-"+k])
    for k in ARMS:
        p["allow-"+k]=dict(kind="allow",config=k,cpu=True,needs=["compile"])
    for i in (1,2):
        for k in (list(ARMS) if i==1 else list(ARMS)[::-1]):
            p[f"p{i}-{k}"]=training(k,12)
    for k in ARMS:
        p["gate-"+k]=dict(kind="gate",config=k,cpu=True,needs=["p1-"+k,"p2-"+k])
    prev=None
    for k in ARMS:
        spec=training(k,512)
        spec["needs"].append("gate-"+k)
        spec["after"]=[] if prev is None else [prev]
        p[k]=spec
        tests=[]
        for u in dev.POINTS:
            e=f"{k}-u{u}"
            p[e]=dict(kind="judge",source=k,python="py40",step=u,needs=[k])
            tests.append(e)
        prev=k+"-report"
        p[prev]=dict(kind="outcome",source=k,cpu=True,needs=[k,*tests])
    p["report"]=dict(kind="report",cpu=True,after=list(p))
    return p


def jobs(root):
    origin.jobs(root)
    check(DETAIL==sha(root.parent/"detail29/plan.json")==read(ROOT/"data/review29/detail29.json")["plan"],"ablation")
    for f in ("tools/rf_origin29.py","tools/rf_drift29.py","robofidelity/rf_train.py"):
        check(sha(ROOT/f)==sha(root.parent/"detail29/repo"/f),"source changed")
    return design()


def allow(root,name):
    mode,bits=ARMS[name]
    src=root.parent/"detail29"
    end=read(src/"lanes-complete.json")
    check(sha(src/"plan.json")==end["plan"]==DETAIL,"paired study")
    if bits==0:
        return dict(eligible=True,reason="Original V3 flags. Require own two pilots.")
    key="pair-"+mode
    if end["states"][key]!="done":
        return dict(eligible=False,reason="incomplete single-update evidence")
    row=drift.receipt(src,key)
    return dict(eligible=row["stable"],reason="first-update paired screen",evidence=sha(src/f"receipts/{key}.json"))


def reference(root):
    src=root.parent/"stack28"
    check(sha(src/"plan.json")==drift.prior("stack28"),"reference")
    original=drift.receipt(src,"stack42-report")
    row=dev.full.report(src,original["job"])
    check(row["eligible"] and row["n"]==original["n"] and row["t6"]==original["t6"],"4.2 timeline")
    z={str(s):[v["strict"],v["fall"]] for s,v in row["final"].items()}
    check(z==read(ROOT/"data/review28/v24.json")["cases"]["fixed"]["by_id"],"4.2 reference")
    return dict(by_id=z,t6=row["t6"],n=row["n"])


def summary(root,job):
    statuses={k:read(root/f"state/{k}.json")["state"] for k in job["after"]}
    ref=reference(root)
    v3=read(ROOT/"data/review28/v24.json")["cases"]["V24"]
    observed={}
    for key in ARMS:
        report=key+"-report"
        if statuses[report]!="done":
            continue
        r=drift.receipt(root,report)
        entry=r["screen"]
        observed[key]=dict(**entry,vs_42=restore.contrast(entry,ref),vs_v3=restore.contrast(entry,v3))
    return dict(eligible=all(v=="done" for v in statuses.values()),observed=observed,states=statuses,
                formal_speedup=None,scope="Development ablation. No isolated causal claim for version.")


def measure(root,folder,job):
    k=job["kind"]
    if k=="source":
        reference(root)
        return dev.measure(root,folder,job)
    if k=="allow":
        return allow(root,job["config"])
    if k in ("pilot","train"):
        with origin.corrections(job["mode"]) as tags,drift.flags("40",job["bits"]):
            r=dev.execute(root,folder,job)
        return dict(**r,corrections=tags)
    if k=="gate":
        return restore.gate(root,job)
    if k=="judge":
        return dev.full.judge(root,folder,job)
    if k=="outcome":
        r=dev.full.report(root,job)
        base=read(ROOT/"data/review28/v24.json")["cases"]
        b=base["B1"]
        row={key:r[key] for key in ("n","retained","wall_s","t6","train_s","judge_s","history")}
        for field in ("strict","fall","joint_limit","nonfinite","warnings"):
            row[field]=sum(v[field] for v in r["final"].values())
        row.update(by_id={str(s):[v["strict"],v["fall"]] for s,v in r["final"].items()})
        screen=restore.assess(row,dict(**b["control"],n=b["n"],t6=b["t6"]),base["B0"]["t6"])
        if not r["eligible"]:
            screen.update(quality_and_time_screen=False,conditional_ratio=None)
        row.update(repeatable=r["eligible"],versus_B1=screen)
        write(folder/"comparison.json",row)
        return dict(**r,screen=row)
    check(k=="report","stage")
    r=summary(root,job)
    write(folder/"comparison.json",r)
    return r
