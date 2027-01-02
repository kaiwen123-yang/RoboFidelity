"""Fresh first-block dose comparisons. Preserve the earlier selection table and separate all clocks."""
from __future__ import annotations

from pathlib import Path

from tools import rf_delivery02 as delivery,rf_width02 as experiments
from tools.rf_drift29 import receipt
from tools.rf_pool import check,sha,read,write

ROOT=Path(__file__).resolve().parents[1]
ARMS=experiments.METHODS
DOSES={128:"arena02",192:"medium02",256:"half02"}


def design(inputs):
    plan={}
    for k,h in inputs.items():
        plan["read-"+k]=dict(kind="read",cpu=True,batch=k,fp=h,
                hold=[f"../{k}/lanes-complete.json#plan","==",h])
    plan["report"]=dict(kind="report",cpu=True,after=list(plan))
    return plan


def jobs(root):
    inputs={}
    for name in ("recount02","medium02","half02"):
        d=root.parent/name
        inputs[name]=sha(d/"plan.json")
        check(read(d/"registration.json")["plan"]==inputs[name],"original registration")
    check(sha(ROOT/"tools/rf_delivery02.py")==sha(root.parent/"recount02/repo/tools/rf_delivery02.py"),
          "same decision rule")
    return design(inputs)


def comparisons():
    # Compare like-for-like doses and the ranking effect at each fixed dose.
    pairs=[(f"{d}/{a}",f"arena02/{a}") for d in ("medium02","half02") for a in ARMS]
    pairs.extend((f"{d}/signed",f"{d}/{b}") for d in DOSES.values() for b in ARMS if b!="signed")
    pairs.extend((f"half02/{a}",f"medium02/{a}") for a in ARMS)
    return tuple(pairs)


def accepted(root,j):
    name=j["batch"]
    d=root.parent/name
    end=read(d/"lanes-complete.json")
    check(sha(d/"plan.json")==j["fp"]==end["plan"],"input identity")
    if name=="recount02":
        if end["states"]["report"] not in ("done","negative"):
            return dict(eligible=False,reason=end["states"]["report"],methods={})
        r=read(d/"receipts/report.json")
        check(r["plan"]==j["fp"] and r["job"]==read(d/"registration.json")["jobs"]["report"]
              and r["eligible"]==(end["states"]["report"]=="done"),"existing result identity")
        return dict(eligible=True,methods=r["all_methods"],first_result=sha(d/"receipts/report.json"),
                    complete=r["summary"]["complete_baselines"])
    r=delivery.source_report(root.parent,name,j["fp"])
    for k,t in r["methods"].items():
        if not t["available"]:
            continue
        a=k.split("/")[1]
        tr=receipt(d,a)
        q=tr["quota"]
        check(q==experiments.DOSE[name] and tr["job"]["fixed_quota"]==q and
              t["high"]*512==t["work"]*q and t["requested_steps"]==20*t["work"]+80*t["high"] and
              t["calibration_s"]>0,"dose and charged selection")
        t.update(fixed_quota=q,kernel_mapping=tr["mapping"])
    return r


def combine(rows):
    controls=(*delivery.SIMPLE,*(f"{d}/{a}" for d in ("medium02","half02") for a in ARMS if a!="signed"))
    renewed=delivery.totals(rows,simple_methods=controls,contrasts=comparisons())
    expected={f"{d}/{a}" for d in DOSES.values() for a in ARMS}
    missing=sorted(k for k in expected if not rows.get(k,{}).get("available") or not rows[k]["accepted"])
    return dict(complete_all_doses=not missing,unavailable_or_not_reproduced=missing,tradeoff=renewed,
                formal_speedup=None,scope="Exploratory dose response on the first development identities. "
                "No change to the previous selection or to B2.")


def measure(root,folder,j):
    if j["kind"]=="read":
        r=accepted(root,j)
    else:
        states={k:read(root/f"state/{k}.json")["state"] for k in j["after"]}
        rows={}
        for key,state in states.items():
            if state=="done":
                row=receipt(root,key)
                check(not rows.keys()&row["methods"].keys(),"overlap")
                rows.update(row["methods"])
        table=combine(rows)
        r=dict(eligible=all(t=="done" for t in states.values()) and table["complete_all_doses"]
               and table["tradeoff"]["complete_baselines"],states=states,methods=rows,**table)
    write(folder/"comparison.json",r)
    return r
