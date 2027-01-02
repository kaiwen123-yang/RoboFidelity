"""Conditional full six-job test. Recompute all 48 examinations and preserve per-job clocks."""
from __future__ import annotations

from pathlib import Path
import time
from unittest.mock import patch

from tools import rf_fleet02 as fleet,rf_wide_eval as evaluator,rf_long26 as fixed
from tools.rf_drift29 import receipt
from tools.rf_pool import check,read,sha,write
from tools.rf_reconcile26 import STEPS,timeline,score

ROOT=Path(__file__).resolve().parents[1]


def design(fp):
    plan={"compile":dict(kind="admit",cpu=True,screen=fp,
                        hold=["../fleet02/lanes-complete.json#plan","==",fp])}
    plan["full"]=dict(kind="fleet",arm="priced",route="seven-small",cohort=1,mode="winner",
                      updates=512,rules=list(fleet.ARMS),seeds=list(fleet.jobspec.SEEDS),
                      turn=2,python="py42",needs=["compile"])
    plan["align"]=dict(kind="alignment",cpu=True,needs=["full"])
    for i,u in enumerate(STEPS):
        shift=i%len(fleet.ARMS)
        order=fleet.ARMS[shift:]+fleet.ARMS[:shift]
        for a in order:
            key=f"{a}-u{u}"
            plan[key]=dict(kind="judge",python="py40",rule=a,step=u,needs=["align","full"])
    for a in fleet.ARMS:
        plan[a+"-report"]=dict(kind="outcome",cpu=True,rule=a,needs=["full",*[f"{a}-u{u}" for u in STEPS]])
    plan["report"]=dict(kind="report",cpu=True,after=list(plan))
    return plan


def jobs(root):
    d=root.parent/"fleet02"
    fp=sha(d/"plan.json")
    check(fp==read(d/"registration.json")["plan"],"screening plan")
    for name in ("tools/rf_fleet02.py","robofidelity/fleet02.py","tools/rf_wide.py","tools/rf_e26.py",
                 "robofidelity/roll02.py","tools/rf_online02.py","tools/rf_wide_eval.py"):
        check(sha(ROOT/name)==sha(d/"repo"/name),"implementation changed")
    return design(fp)


def admit(root,folder,j):
    d=root.parent/"fleet02"
    check(fleet.original.iso.binding(d)==j["screen"],"screen identity")
    state=read(d/"lanes-complete.json")["states"]
    if state["report"]!="done":
        return dict(eligible=False,reason="no validated packing gain",decision=state["report"])
    report=receipt(d,"report")
    confirm=receipt(d,"selection")
    check(report["selected"]==confirm["selected"] and report["projected_fraction"]>=fleet.MIN_PROJECTED and
          report["selected"]!="serial","signed gain")
    for r in (report,confirm):
        pick,times=fleet.choose(r["by_layout"])
        check(pick==report["selected"] and times==r["relative_savings"],"selection changed")
    elapsed=sum(read(d/f"receipts/{k}.json")["seconds"] for k,v in state.items()
                if v in ("done","negative") and not k.startswith("end-"))
    tested=all(v=="done" for v in state.values())
    kernel=fleet.original.iso.kernel(root,folder)
    check(kernel["binary"]==receipt(d,"compile")["binary"],"solver drift")
    return dict(**kernel,selected=report["selected"],screening_process_s=elapsed,
                complete_meter=tested,selection=sha(d/"receipts/report.json"))


def judge(root,folder,j):
    from tools import rf_worker23,rf_e26
    a,u=j["rule"],j["step"]
    train=receipt(root,"full")
    s=tuple(fleet.jobspec.SEEDS)
    folder_in=root/"runs/full/workers"/a
    check(fixed.evaluation_mode(root)=="captured" and (a,u) in [(r,i) for r in fleet.ARMS for i in STEPS],
          "original evaluation contract")
    clock=time.perf_counter()
    with patch.object(rf_worker23,"policies",evaluator.policies):
        rf_e26.process(folder_in,folder/"scores.json",[(v,u) for v in s],"captured")
    finish=time.time()
    elapsed=time.perf_counter()-clock
    file=folder/"scores-rows.json"
    scores=read(folder/"scores.json")
    full=read(file)
    check(scores["raw"]==sha(file) and scores["rows"]==evaluator.reduce(full) and
          scores["judge"]==evaluator.PIN and scores["physics_ms"]==.2 and
          scores["mjwarp"]=="4.0.0" and full["physics_steps"]==27648*60000 and
          full["worlds"]==27648 and len(full["rows"])==72,"evaluation inputs")
    check([z["seed"] for z in scores["rows"]]==list(s),"identity order")
    for z in scores["rows"]:
        v=train["snapshots"][a][str(z["seed"])][str(u)]
        score(z)
        check(z["update"]==u and z["actor"]==v["actor"] and z["checkpoint"]==v["sha256"],"actor")
    key=f"{a}-u{u}"
    old=root.parent/fleet.REFERENCE[a]
    prior=receipt(old,key)
    path=old/"runs"/key/"scores-rows.json"
    check(prior["raw"]==sha(path) and prior["job"]["step"]==u,"serial origin")
    def cases(raw):
        return {(r["seed"],r["panel"]):fixed.normalized(r) for r in raw["rows"]}
    x,y=cases(full),cases(read(path))
    check(len(x)==72 and x.keys()==y.keys(),"coverage")
    different=[list(k) for k in x if x[k]!=y[k]]
    return dict(eligible=True,different=different,serial_raw=prior["raw"],raw=scores["raw"],rows=scores["rows"],
                returned=finish,elapsed_from_start=finish-train["started"],judge_s=elapsed,formal_speedup=None)


def outcome(root,j):
    name=j["rule"]
    rows={}
    elapsed={}
    cost=[]
    different=[]
    for u in STEPS:
        k=f"{name}-u{u}"
        x=receipt(root,k)
        file=root/"runs"/k/"scores-rows.json"
        check(x["raw"]==sha(file) and evaluator.reduce(read(file))==x["rows"],"row binding")
        rows[u]={q["seed"]:q for q in x["rows"]}
        cost.append(x["elapsed_from_start"])
        for s in rows[u]:
            elapsed[u,s]=x["elapsed_from_start"]
        different.extend([[u,*pair] for pair in x["different"]])
    check(all(b>a for a,b in zip(cost,cost[1:])) and cost[0]>receipt(root,"full")["train_s"],"exam order")
    t=timeline(rows,elapsed)
    hits=sorted(v for _,v in t["confirmations"].values())
    cases={k:sum(z[k] for z in rows[512].values()) for k in ("strict","fall","joint_limit","nonfinite","warnings")}
    d=root.parent/fleet.REFERENCE[name]
    original=receipt(d,name+"-report")
    ok=(not different and t["history"]==original["history"] and cases==original["control"] and
        t["retained"]==original["retained"])
    source=receipt(d,name)
    return dict(eligible=ok,history=t["history"],n=len(hits),retained=t["retained"],counts=cases,
                different=different,complete_at_s=cost[-1],t6_s=hits[5] if len(hits)>=6 else None,
                serial_own_t6_s=original["online_with_setup"],serial_own_training_s=source["seconds"],
                serial_own_wall_s=original["wall_s"]+(source["started_worker"]-source["started"]),
                formal_speedup=None)


def aggregate(root,j):
    states={k:read(root/f"state/{k}.json")["state"] for k in j["after"]}
    incomplete={k:v for k,v in states.items() if v!="done"}
    if incomplete:
        return dict(eligible=False,incomplete=incomplete,formal_speedup=None)
    r=receipt(root,"full")
    admit0=receipt(root,"compile")
    returns={a:receipt(root,a+"-report") for a in fleet.ARMS}
    wall=max(x["complete_at_s"] for x in returns.values())
    base=sum(x["serial_own_wall_s"] for x in returns.values())
    process=sum(x["serial_own_training_s"] for x in returns.values())
    all_six=all(x["t6_s"] is not None for x in returns.values())
    calibration=admit0["screening_process_s"] if admit0["complete_meter"] else None
    fullwith=wall+admit0["seconds"]+calibration if calibration is not None else None
    return dict(eligible=True,selected=r["mode"],one_card_s=wall,serial_sum_s=base,
                whole_work_saving=1.-wall/base,training_process_s=r["seconds"],
                serial_training_sum_s=process,training_process_saving=1.-r["seconds"]/process,
                full_with_screening_s=fullwith,screening_s=calibration,all_reached_six=all_six,
                each_target_at_s=max(v["t6_s"] for v in returns.values()) if all_six else None,
                methods={a:{k:x[k] for k in ("complete_at_s","t6_s","counts","n","retained",
                         "serial_own_t6_s","serial_own_training_s","serial_own_wall_s")} for a,x in returns.items()},
                formal_speedup=None,scope="Measured complete workload vs sum of earlier individual clocks. "
                "Identities repeat across jobs. Exact reproduction does not certify control quality.")


def measure(root,folder,j):
    role=j["kind"]
    if role=="admit":
        return admit(root,folder,j)
    if role=="fleet":
        return fleet.train(root,folder,j,receipt(root,"compile")["selected"])
    if role=="alignment":
        return fleet.check_against_source(root,"full")
    if role=="judge":
        return judge(root,folder,j)
    check(role in ("outcome","report"),"stage")
    result=outcome(root,j) if role=="outcome" else aggregate(root,j)
    write(folder/"comparison.json",result)
    return result
