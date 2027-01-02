"""Reconstruct fresh-cohort costs and quality from signed per-identity evidence after each terminal batch."""
from __future__ import annotations

from pathlib import Path
import math

from tools import rf_anchor02 as v3,rf_review27 as review, rf_wide_eval as evaluator
from tools.rf_pool import read,check,write,sha
from tools.rf_reconcile26 import STEPS,timeline,signature
from tools.rf_drift29 import receipt as bound_receipt

SOURCES=("roster02","arena02","shared02","tempo02","sign02","move02","compact02",
         "fixed02","single02","twin02","price02","repack02")
BASELINE=("single02/B0","shared02/B1","roster02/V24")
FIXED=(BASELINE[1],BASELINE[2],*(f"fixed02/{k}" for k in ("rowcone","high","low","periodic","official42")))
SIMPLE=tuple(f"{n}/{a}" for n in ("tempo02","arena02") for a in ("random","physical","mixed"))
PRIMARY=(("arena02/signed","arena02/random"),("tempo02/signed","tempo02/random"),
         ("twin02/paired","twin02/split"),("price02/priced","price02/equal"),
         ("price02/priced","price02/value"),("repack02/dynamic","repack02/waves"),
         ("repack02/dynamic","price02/priced"),("move02/dynamic","move02/waves"),
         ("move02/dynamic","tempo02/signed"))
METHODS=("arena02/signed","arena02/stable","tempo02/signed","tempo02/stable","twin02/paired",
         "twin02/guarded","price02/value","price02/priced","repack02/dynamic","move02/dynamic")
WORK=24*512*32*512


def design(bindings):
    jobs={}
    for name,h in bindings.items():
        jobs["read-"+name]=dict(kind="read",cpu=True,python="py42",batch=name,fingerprint=h,
                               hold=[f"../{name}/lanes-complete.json#plan","==",h])
    jobs["report"]=dict(kind="summary",cpu=True,python="py42",after=list(jobs))
    return jobs


def jobs(root):
    bindings={}
    for name in SOURCES:
        d=root.parent/name
        h=sha(d/"plan.json")
        check(read(d/"registration.json")["plan"]==h,"signed "+name)
        bindings[name]=h
    return design(bindings)


def qualified(reference,x):
    q=reference["counts"]
    actual=x["counts"]
    checks=dict(aligned=reference["initial"]==x["initial"] and x["work"]==reference["work"]==WORK,
                reproduced=reference["accepted"] and x["accepted"],
                confirmed=x["n"]>=reference["n"],target=x["t6"] is not None and reference["t6"] is not None,
                strict=100*(actual["strict"]-q["strict"])>=-2*24*960,
                falls=actual["fall"]<=q["fall"],
                safe=actual["nonfinite"]==actual["joint_limit"]==0)
    return dict(ok=all(checks.values()),failed=[k for k,v in checks.items() if not v],
                strict_gap=max(0,math.ceil(q["strict"]-.02*24*960)-actual["strict"]),
                falls_over=max(0,actual["fall"]-q["fall"]),confirmed_gap=max(0,reference["n"]-x["n"]))


def source_report(base,name,h,block=1):
    d=base/name
    reg=read(d/"registration.json")
    end=read(d/"lanes-complete.json")
    check(end["plan"]==reg["plan"]==sha(d/"plan.json")==h and
          reg["jobs"].keys()==end["states"].keys(),"terminal plan")
    def receipt(k):
        r=read(d/"receipts"/(k+".json"))
        check(r["plan"]==h and r["id"]==k and r["job"]==reg["jobs"][k] and
              end["states"][k] in ("done","negative") and r["eligible"]==(end["states"][k]=="done"),
              "report "+k)
        return r
    out={}
    for key,j in reg["jobs"].items():
        if j["kind"] not in ("train","v3") or j.get("updates")!=512:
            continue
        terminal=key+"-report"
        full_key=name+"/"+key
        if end["states"][terminal] not in ("done","negative"):
            out[full_key]=dict(available=False,reason=end["states"][terminal])
            continue
        tr,r=receipt(key),receipt(terminal)
        check(tr["eligible"] and tr["work"]==WORK and j["seeds"]==list(v3.NEW[block]),"same workload")
        if j["kind"]=="v3":
            z=d/"runs"/key/"identities.json"
            check(sha(z)==tr["index"],"V3 index")
            initial={s:[v["initial"],v["schedule"]] for s,v in read(z).items()}
        else:
            initial=tr["initial"]
            folder=d/"runs"/key
            check(sha(folder/"trace.json")==tr["trace"] and sha(folder/"physics.json")==tr["physics"] and
                  read(folder/"physics.json")["assignments"]==tr["trace"],"effective trainer")
            if "allocator" in tr:
                check(sha(folder/"allocation.npz")==tr["allocator"]["digest"],"recorded decisions")
        check(set(initial)==set(map(str,j["seeds"])),"initialization")
        records={}
        clocks={}
        times=[]
        raw=[]
        per_panel=[]
        for u in STEPS:
            label=f"{key}-u{u}"
            entry=receipt(label)
            path=d/"runs"/label/"scores-rows.json"
            check(entry["eligible"] and sha(path)==entry["raw"],"raw")
            original=read(path)
            check(len(original["rows"])==72 and original["worlds"]==27648 and original["mjwarp"]=="4.0.0"
                  and original["physics_steps"]==27648*60000 and evaluator.reduce(original)==entry["rows"],
                  "native evaluation rows")
            records[u]={z["seed"]:z for z in entry["rows"]}
            check(sorted(records[u])==j["seeds"] and entry["mode"]=="captured","cohort")
            for s,z in records[u].items():
                check(z["update"]==u and z["checkpoint"]==tr["checkpoints"][str(s)][str(u)],"policy clock")
                value=entry["returned"]-tr["started_worker"]
                check(value==entry["clock"][str(s)] and value>=tr["train_s"],"elapsed endpoint")
                clocks[u,s]=value
            times.append(entry["returned"])
            raw.append(entry["raw"])
            cases={(v["seed"],v["panel"]):v3.fixed.normalized(v) for v in original["rows"]}
            check(set(cases)=={(s,q) for s in j["seeds"] for q in ("straight","lag30","now")},
                  "unique raw cases")
            per_panel.extend(cases[p] for p in sorted(cases))
        check(all(y>x for x,y in zip(times,times[1:])),"ordered exams")
        curve=timeline(records,clocks)
        hits=sorted(t for _,t in curve["confirmations"].values())
        t6=hits[5] if len(hits)>=6 else None
        wall=max(clocks.values())
        check(r["n"]==len(hits) and r["t6"]==t6 and r["wall_s"]==wall and r["history"]==curve["history"]
              and r["retained"]==curve["retained"],"delivery reconstruction")
        counts={f:sum(row[f] for row in records[512].values()) for f in
                ("strict","fall","joint_limit","nonfinite","warnings")}
        if "control" in r:
            check(counts==r["control"],"totals")
        start=tr["started_worker"]-tr["started"]
        calibration=r.get("calibration_s",0.)
        if name=="compact02":
            tail=key[len("selected"):]
            meter=["compile","build",f"gate-{tail}",*(k for k in reg["jobs"] if k.startswith("verify-")),
                   *(k for k in reg["jobs"] if k.startswith(("p1-","p2-")) and k.endswith("-"+tail))]
            validation=sum(receipt(k)["seconds"] for k in meter)
        else:
            validation=r.get("validation_s",0.)
        check(start>=0 and validation>=0 and calibration>=0,"cost ledger")
        online=None if t6 is None else t6+start
        cold=None if online is None else online+calibration
        if "online_with_setup" in r:
            check(r["online_with_setup"]==online,"same online clock")
        if "first_use_s" in r:
            check(r["first_use_s"]==cold,"same cold start")
        out[full_key]=dict(available=True,accepted=r["eligible"],initial=signature(initial),work=tr["work"],
            counts=counts,history=r["history"],n=len(hits),retained=r["retained"],t6=t6,online=online,
            calibration_s=calibration,validation_s=validation,setup_s=start,cold=cold,
            validated=None if cold is None else cold+validation,wall_s=wall,train_s=tr["train_s"],
            actual_rate=3600*len(hits)/(wall+start+calibration),high=tr.get("high",WORK),
            requested_steps=tr.get("requested_steps",100*WORK),extra_steps=tr.get("extra_steps",0),
            replays=tr.get("replays",0),quota_histogram=tr.get("quota_histogram"),
            proof=dict(report=sha(d/f"receipts/{terminal}.json"),raw=raw,aligned_rows=signature(per_panel)),
            by_id={str(s):[int(v["strict"]),int(v["fall"]),int(s in curve["confirmations"])]
                   for s,v in records[512].items()})
    return dict(eligible=True,fp=h,source=reg["source"],methods=out,
                exceptions={k:v for k,v in end["states"].items() if v!="done"})


def ratio(ref,row,clock):
    a,b=ref.get(clock),row.get(clock)
    return a/b if a is not None and b is not None and b>0 else None


def totals(rows,baseline=BASELINE,reference_methods=FIXED,simple_methods=SIMPLE,contrasts=PRIMARY):
    """Withhold all quality-matched ratios if any required V3 layout, workload or confirmation is absent."""
    values={k:v for k,v in rows.items() if v["available"]}
    missing=[k for k in baseline if k not in values]
    report=dict(complete_baselines=False,missing=missing,formal_speedup=None,
                scope="One fresh development cohort. Fastest observed fixed control is not a frozen B2.")
    if missing:
        return report
    b0,b1,wide=[values[k] for k in baseline]
    matched=all(r["accepted"] and r["initial"]==b1["initial"] and r["work"]==WORK and
                r["proof"]["aligned_rows"]==b1["proof"]["aligned_rows"] for r in (b0,b1,wide))
    report["matched_inputs_and_V3"]=matched
    verdict={k:qualified(b1,r) for k,r in values.items()}
    report["quality"]=verdict
    report["unavailable"]=[k for k in rows if k not in values]
    report["comparisons"]={}
    for a,c in contrasts:
        if a not in values or c not in values:
            continue
        x,y=values[a],values[c]
        if not (x["initial"]==y["initial"] and x["accepted"] and y["accepted"]):
            continue
        out={}
        check(x["by_id"].keys()==y["by_id"].keys(),"paired policies")
        for i,(name,n) in enumerate((("strict_pp",960),("fall_pp",1152),("confirmed_pp",1))):
            def scaled(r):
                return [[100*r["by_id"][s][i]/n for s in sorted(r["by_id"])]]
            out[name]=review.summary(scaled(y),scaled(x))
        report["comparisons"][a+"-vs-"+c]=out
    if not matched or not all(verdict[k]["ok"] for k in baseline):
        return report
    report["complete_baselines"]=True
    report["screens"]={}
    for clock in ("online","cold","validated"):
        def best(methods):
            valid=[k for k in methods if k in values and verdict[k]["ok"] and values[k][clock] is not None]
            return min(valid,key=lambda k:values[k][clock]) if valid else None
        fixed=best(reference_methods)
        simple=best((*reference_methods,*simple_methods))
        check(fixed is not None and simple is not None,"missing eligible benchmark")
        table={}
        for k,r in values.items():
            if not verdict[k]["ok"]:
                continue
            cost=r[clock]
            check(cost is not None,"qualified time")
            table[k]=dict(vs_B0=ratio(b0,r,clock),vs_B1=ratio(b1,r,clock),
                          vs_fixed=ratio(values[fixed],r,clock),vs_simple=ratio(values[simple],r,clock),
                          tenfold=10*cost<=b0[clock],fixed_saving=1-cost/values[fixed][clock],
                          at_least_15pct=cost<=.85*values[fixed][clock],time_s=cost)
        report["screens"][clock]=dict(best_fixed=fixed,best_simple=simple,methods=table)
    return report


def measure(root,folder,j):
    if j["kind"]=="read":
        result=source_report(root.parent,j["batch"],j["fingerprint"])
    else:
        check(j["kind"]=="summary" and len(set(j["after"]))==len(SOURCES)
              and set(j["after"])=={"read-"+s for s in SOURCES},"decision completeness")
        plan=read(root/"plan.json")
        check(plan["jobs"]["report"]==j,"final summary identity")
        states={k:read(root/f"state/{k}.json")["state"] for k in j["after"]}
        check(all(v in ("done","negative","blocked","failed","skipped") for v in states.values()),
              "unfinished inputs")
        rows={}
        bound={}
        for key,v in states.items():
            if v!="done":
                continue
            report=bound_receipt(root,key)
            batch=key.removeprefix("read-")
            source=plan["jobs"][key]
            check(report["job"]==source and source["batch"]==batch and
                  report["fp"]==source["fingerprint"] and all(
                      k.startswith(batch+"/") for k in report["methods"]),"source binding")
            check(not rows.keys()&report["methods"].keys(),"duplicate")
            rows.update(report["methods"])
            bound[batch]=sha(root/f"receipts/{key}.json")
        summary=totals(rows)
        result=dict(eligible=all(v=="done" for v in states.values()) and summary["complete_baselines"],
                    states=states,inputs=bound,summary=summary,all_methods=rows,formal_speedup=None)
    write(folder/"comparison.json",result)
    return result
