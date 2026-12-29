"""Policy-level prewarnings, counterfactual routing and time-matched GPU controls."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import time

from tools import rf_rescue29 as old, rf_review27 as review
from tools.rf_pool import read,write,check,sha
from tools.rf_drift29 import receipt
from robofidelity import alert29 as alarm

ROOT=Path(__file__).resolve().parents[1]
DEV=old.dev
IDS=tuple(DEV.IDS)
RESCUE=read(ROOT/"data/review29/rescue29.json")["plan"]
REFS={"watch29":"control","pulse29":"draw","triage29":"control","protect29":"control"}


def external(d,bound):
    check(sha(d/"plan.json")==bound==read(d/"registration.json")["plan"]==
          read(d/"lanes-complete.json")["plan"],"immutable "+d.name)
    return d


def design(name,watch_hash=None):
    arms=alarm.SETS[name]
    initial=name=="watch29"
    if not initial:
        check(isinstance(watch_hash,str) and len(watch_hash)==64,"monitor binding")
    before,expect=("rescue29",RESCUE) if initial else ("watch29",watch_hash)
    p={"compile":dict(kind="source",cpu=True,hold=[f"../{before}/lanes-complete.json#plan","==",expect])}
    def training(k,n):
        return dict(kind="pilot" if n==12 else "train",python="py42",arm="priced",config=k,
                    seeds=list(IDS),updates=n,layout="direct",route="seven-small",needs=["compile","allow-"+k])
    for k in arms:
        p["allow-"+k]=dict(kind="allow",cpu=True,config=k,needs=["compile"])
    for i in (1,2):
        for k in (arms if i==1 else arms[::-1]):
            p[f"p{i}-{k}"]=training(k,12)
    for k in arms:
        p["gate-"+k]=dict(kind="gate",cpu=True,config=k,needs=["p1-"+k,"p2-"+k])
    prev=None
    for k in arms:
        spec=training(k,512)
        spec["needs"].append("gate-"+k)
        spec["after"]=[] if not prev else [prev]
        p[k]=spec
        panels=[]
        for u in DEV.POINTS:
            key=f"{k}-u{u}"
            p[key]=dict(kind="judge",source=k,step=u,python="py40",needs=[k])
            panels.append(key)
        prev=k+"-report"
        p[prev]=dict(kind="outcome",source=k,cpu=True,needs=[k,*panels])
        if initial:
            p["fit-"+k]=dict(kind="fit",source=k,cpu=True,needs=[prev])
            prev="fit-"+k
    p["report"]=dict(kind="summary",cpu=True,after=list(p))
    return p


def jobs(root):
    DEV.full.jobs(root)
    old.historical(root)
    check(sha(root.parent/"rescue29/plan.json")==RESCUE,"rescue")
    h=None
    if root.name!="watch29":
        d=root.parent/"watch29"
        h=sha(d/"plan.json")
        check(h==read(d/"registration.json")["plan"],"watch plan")
        for f in ("tools/rf_alarm29.py","robofidelity/alert29.py"):
            check(sha(ROOT/f)==sha(d/"repo"/f),"monitor code")
    return design(root.name,h)


def watch(root):
    bound=read(root/"plan.json")["jobs"]["compile"]["hold"][2]
    return external(root.parent/"watch29",bound)


def deployed(root):
    if root.name=="watch29":
        return {}
    d=watch(root)
    key="fit-"+alarm.profile(root.name)
    r=receipt(d,key)
    f=d/"runs"/key/"models.json"
    check(sha(f)==r["models"],"monitor digest")
    return read(f)


def allow(root,arm):
    if root.name=="watch29":
        return dict(eligible=True)
    d=watch(root)
    tag="fit-"+alarm.profile(root.name)
    if read(d/"lanes-complete.json")["states"][tag]!="done":
        return dict(eligible=False,reason="reference trace incomplete")
    models=deployed(root)
    if root.name=="triage29" and models[arm[-3:]]["effect"] is None:
        return dict(eligible=False,reason="no verified paired treatment")
    return dict(eligible=True,source_model=receipt(d,tag)["models"])


def hash_log(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True,allow_nan=False).encode()).hexdigest()


def validate_trace(study,name,trace,log,events,models,n):
    check(set(trace["trajectory"])==set(map(str,IDS)) and len(trace["costs"])==n,"trace size")
    hist=Counter()
    for i,seed in enumerate(IDS):
        records=log[seed]
        traj=trace["trajectory"][str(seed)]
        check(len(records)==len(traj)==n,"policy history")
        plans,replayed=alarm.rerun(study,name,seed,records,models)
        check(replayed==events[seed],"decisions replay")
        for (q,_),m,row,step in zip(plans,records,traj,trace["costs"],strict=True):
            check(hash_log(m)==row["metrics"],"unaltered learner telemetry")
            actual=step["quota"][i]
            check(actual==(q or step["proposed"][i]),"controller applied")
            hist[actual]+=1
        if study=="pulse29" and n==512:
            check(sum(a==256 for a,_ in plans)==64 and sum(a==128 for a,_ in plans)==448,"equal pulses")
    check(all(z["high"]==32*sum(z["quota"]) for z in trace["costs"]),"physical work")
    return dict(hist)


def train(root,folder,j):
    from tools import rf_wide
    arm=j["config"]
    begin=time.perf_counter()
    source=receipt(root,"compile")
    check(source["binary"]==sha(root/"runs/compile/guarded.so"),"protected solver")
    table=DEV.b.decode(source)
    model=deployed(root)
    logs={s:[] for s in IDS}
    events={s:[] for s in IDS}
    klass=alarm.private_class(root.name,arm,model,logs,events)
    log=rf_wide.Pool.log
    def observe(pool,batch,stats):
        out=log(pool,batch,stats)
        for slot,r in zip(pool.slot,out,strict=True):
            seed=int(slot["seed"])
            check(len(logs[seed])+1==int(slot["update"]),"private observation lag")
            logs[seed].append(r.copy())
        return out
    setup=time.perf_counter()-begin
    with patch.object(rf_wide.Pool,"log",observe),patch.object(DEV.policy,"Demand",klass):
        rec=DEV.b.train(root,folder,j,layout="direct",route="seven-small",table=table)
    check(rec["trace"]==sha(folder/"trace.json"),"training receipt")
    trace=read(folder/"trace.json")
    hist=validate_trace(root.name,arm,trace,logs,events,model,j["updates"])
    check(rec["high"]==32*sum(a*b for a,b in hist.items()),"work")
    meta=read(folder/"physics.json")
    meta.update(allocator=arm,method=root.name,precision_histogram=hist,positions_are_kernel_lanes=True)
    write(folder/"physics.json",meta)
    write(folder/"online.json",dict(history=logs,events=events))
    rec.update(physics=sha(folder/"physics.json"),distribution=hist,calibration=source["costs"],
               online=sha(folder/"online.json"),setup_s=setup,
               activated=[s for s,v in events.items() if any(x["active"] for x in v)])
    if j["kind"]=="train":
        early={s:v[:12] for s,v in trace["trajectory"].items()}
        diffs=[]
        for i in (1,2):
            key=f"p{i}-{arm}"
            diffs.append(DEV.relay.mismatch(DEV.relay.tracefile(root/"runs"/key,receipt(root,key)),early))
        rec.update(exact_prefix=not any(diffs),pilot_first=diffs)
    return rec


def telemetry(root,arm):
    f=root/"runs"/arm/"online.json"
    check(sha(f)==receipt(root,arm)["online"],"telemetry")
    return read(f)


def rows(root,arm,u):
    k=f"{arm}-u{u}"
    r=receipt(root,k)
    check(sha(root/"runs"/k/"scores-rows.json")==r["raw"],"external scoring")
    a={v["seed"]:v for v in r["rows"]}
    check(set(a)==set(IDS),"complete panel")
    return a


def rates(panel):
    return {s:[v["strict"]/960,v["fall"]/1152] for s,v in panel.items()}


def train_treatment(root,base,u,x):
    """Separate access to training outcomes. Never used by a running policy."""
    name={384:"tail256",448:"tail512"}[u]
    src=external(root.parent/"rescue29",RESCUE)
    status=read(src/"lanes-complete.json")["states"]
    if status[name+"-report"]!="done":
        return None,dict(available=False,reason=status[name+"-report"])
    a=receipt(src,name)
    path=src/"runs"/name
    tr=DEV.relay.tracefile(path,a)
    check(all(tr[k][:u]==base[k][:u] for k in tr) and set(tr)==set(base),"matched treatment prefix")
    check(all(tr[k][i]["rng"]==base[k][i]["rng"] for k in tr for i in range(512)),"paired RNG")
    left,right=rows(root,"control",u),rows(src,name,u)
    check(all(left[s][key]==right[s][key] for s in IDS for key in left[s]
              if key not in ("method","checkpoint")),"same decision point")
    same=rates(rows(root,"control",512))
    treated=rates(rows(src,name,512))
    deltas={s:[a-b for a,b in zip(treated[s],same[s],strict=True)] for s in IDS}
    models=alarm.fit_block(IDS,x,deltas)
    expected={s:alarm.predict(alarm.selected(models,s)["model"],x[s]) for s in IDS}
    return models,dict(available=True,method=name,delta=deltas,predicted=expected)


def fit(root,folder,arm):
    log=telemetry(root,arm)["history"]
    trace=DEV.relay.tracefile(root/"runs"/arm,receipt(root,arm))
    models={}
    diagnostics={}
    for u in alarm.CUTS:
        now,after=[rates(rows(root,arm,k)) for k in (u,u+64)]
        x={s:alarm.input_vector(log[str(s)][:u],u) for s in IDS}
        y={s:alarm.outcomes(now[s][0],after[s]) for s in IDS}
        risk=alarm.train_models(IDS,x,y)
        report=alarm.assess(IDS,risk,x,y)
        effect=None
        if arm=="control" and u in (384,448):
            effect,report["effect"]=train_treatment(root,trace,u,x)
        models[str(u)]=dict(risk=risk,effect=effect)
        diagnostics[str(u)]=report
    if arm=="control":
        diagnostics["matched_choices"]=screen_choices(log,models,diagnostics)
    write(folder/"models.json",models)
    write(folder/"comparison.json",diagnostics)
    return dict(eligible=True,models=sha(folder/"models.json"),diagnostics=sha(folder/"comparison.json"),
                columns=list(alarm.CHANNELS),regularization=alarm.ALPHA)


def screen_choices(log,models,diagnostics):
    """Apply only out-of-fold predictions. Outcome differences stay in the offline report."""
    out={}
    for arm in alarm.SETS["triage29"]:
        u=int(arm[-3:])
        z=diagnostics[str(u)]["effect"]
        if not z["available"]:
            out[arm]=dict(available=False)
            continue
        ids=[s for s in IDS if alarm.event("triage29",arm,s,log[str(s)][:u],models)["active"]]
        out[arm]=dict(available=True,selected=ids,count=len(ids),
                      predicted_sign_matches=sum(z["predicted"][s][0]*z["delta"][s][0]>0 for s in IDS),
                      paired_success_pp=sum(z["delta"][s][0] for s in ids)*100/len(IDS),
                      paired_fall_pp=sum(z["delta"][s][1] for s in ids)*100/len(IDS))
    return out


def verify_routes(root,arm,reference,conditional):
    """Every conditional branch must reproduce the chosen matched full run per identity."""
    tr=receipt(root,arm)
    actual=DEV.relay.tracefile(root/"runs"/arm,tr)
    ref=receipt(reference,"control")
    variant="tail256" if arm.endswith("384") else "tail512"
    picks=set(tr["activated"])
    other=external(root.parent/"rescue29",RESCUE)
    refs=[(reference,"control",ref),(other,variant,receipt(other,variant))]
    sources=[DEV.relay.tracefile(d/"runs"/k,r) for d,k,r in refs]
    bad=[]
    for i in IDS:
        s=str(i)
        q=int(i in picks)
        if actual[s]!=sources[q][s] or any(
            tr["snapshots"][s][str(u)][f]!=refs[q][2]["snapshots"][s][str(u)][f]
            for u in DEV.POINTS for f in ("identity","actor")):
            bad.append(i)
    for u in DEV.POINTS:
        candidates=[rows(d,k,u) for d,k,_ in refs]
        for s,v in rows(root,arm,u).items():
            refrow=candidates[int(s in picks)][s]
            if any(v[f]!=refrow[f] for f in v if f not in ("method","checkpoint")):
                bad.append(s)
    conditional["route_mismatches"]=sorted(set(bad))
    return not bad


def outcome(root,j):
    k=j["source"]
    r=old.outcome(root,j)
    screen=r["screen"]
    record=receipt(root,k)
    screen["activated"]=record["activated"]
    if root.name=="watch29":
        if k=="plain":
            past=old.historical(root)
            a="constant-direct"
            compare=DEV.b.compare(root/"runs"/k,record,past/"runs"/a,receipt(past,a))
            screen["long_repeat"]=compare
            r["eligible"]=r["eligible"] and compare["eligible"]
        # Do not release a calibration if the underlying policy run diverged.
        if r["eligible"]:
            past=old.historical(root)
            refname="price-direct" if k=="control" else "constant-direct"
            for u in DEV.POINTS:
                p=rows(past,refname,u)
                for i,w in rows(root,k,u).items():
                    check(all(w[f]==p[i][f] for f in w if f not in ("method","checkpoint")),"reference scores")
    else:
        base=watch(root)
        source=alarm.profile(root.name)
        ref=receipt(base,source+"-report")
        screen["vs_logged_reference"]=old.contrast(screen,ref["screen"])
        if root.name=="triage29":
            ok=verify_routes(root,k,base,screen)
            r["eligible"]=r["eligible"] and ok
        screen["fit_seconds"]=receipt(base,"fit-"+source)["seconds"]
        screen["training_reference_seconds"]=ref["wall_s"]
    # The worker clock starts in b.train. Add input and model setup once, without double counting.
    screen["setup_s"]=max(record["setup_s"],record["started_worker"]-record["started"])
    start=r["t6"]
    elapsed=None if start is None else start+screen["setup_s"]
    if root.name=="triage29":
        treatment="tail256" if k.endswith("384") else "tail512"
        screen["paired_calibration_s"]=receipt(root.parent/"rescue29",treatment+"-report")["wall_s"]
    new_cost=sum(screen.get(q,0.) for q in ("fit_seconds","training_reference_seconds","paired_calibration_s"))
    historical_cost=sum(record["calibration"][q] for q in ("calibration_span_s","gpu_price_span_s","table_s"))
    screen["reused_solver_calibration"]=record["calibration"]
    baseline=read(ROOT/"data/review28/v24.json")["cases"]
    q=baseline["B1"]
    ref=dict(**q["control"],n=q["n"],t6=q["t6"])
    for field,cost in (("online",0.),("first_use",new_cost),("serial_cost_scenario",new_cost+historical_cost)):
        total=None if elapsed is None else elapsed+cost
        test=old.assess(dict(screen,t6=total),ref,baseline["B0"]["t6"])
        if not r["eligible"]:
            test.update(quality_and_time_screen=False,conditional_ratio=None)
        screen[field]=dict(**test,elapsed=total)
    screen["base_clock_only"]=screen.pop("versus_B1")
    screen["repeatable"]=r["eligible"]
    # Only the full clock is used for the candidate screen.
    r["screen"]=screen
    return r


def summary(root,j):
    st={k:read(root/f"state/{k}.json")["state"] for k in j["after"]}
    reports={}
    for arm in alarm.SETS[root.name]:
        k=arm+"-report"
        if st[k] in ("done","negative"):
            z=read(root/f"receipts/{k}.json")
            check(z["plan"]==sha(root/"plan.json") and z["id"]==k and z["eligible"]==(st[k]=="done"),"report")
            reports[arm]=z["screen"]
    if root.name in ("watch29","pulse29"):
        base=reports.get(REFS[root.name])
    else:
        d=watch(root)
        base=receipt(d,"control-report")["screen"] if read(d/"lanes-complete.json")["states"]["control-report"]=="done" else None
    contrasts={}
    if base and base["repeatable"]:
        for k,v in reports.items():
            if k!=REFS[root.name] and v["repeatable"]:
                contrasts[k]=old.contrast(v,base)
    return dict(eligible=all(s=="done" for s in st.values()),states=st,measured=reports,paired=contrasts,
                reference=REFS[root.name],formal_speedup=None,
                scope="D54 development, 24 matched identities. Reused solver calibration. B2 not frozen.")


def measure(root,folder,job):
    kind=job["kind"]
    if kind=="source":
        return old.measure(root,folder,job)
    if kind=="allow":
        return allow(root,job["config"])
    if kind in ("pilot","train"):
        return train(root,folder,job)
    if kind=="gate":
        return old.gate(root,job)
    if kind=="judge":
        return DEV.full.judge(root,folder,job)
    if kind=="fit":
        return fit(root,folder,job["source"])
    if kind=="outcome":
        r=outcome(root,job)
        write(folder/"comparison.json",r["screen"])
        return r
    check(kind=="summary","alarm stage")
    report=summary(root,job)
    write(folder/"comparison.json",report)
    return report
