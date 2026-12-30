"""From-scratch Go2 tests for failure prevention. No remote evaluator in the online decision."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import time

from tools import rf_alarm29 as prior,rf_scan30 as scan,rf_replay29 as replay
from tools import rf_rescue29 as old,rf_drift29 as drift,rf_origin29 as origin
from tools.rf_pool import read,write,check,sha
from tools.rf_drift29 import receipt
from tools.rf_alarm29 import rows,rates,telemetry,hash_log,external
from tools.rf_scan30 import prefix
from robofidelity import guard30 as policy

ROOT=Path(__file__).resolve().parents[1]
DEV=old.dev
IDS=prior.IDS
PREV=dict(zip(policy.ARMS,("protect29",*list(policy.ARMS)[:-1]),strict=True))
WARN=("window30","guard30","joint30")


def design(name,bindings):
    arms=policy.ARMS[name]
    upstream=PREV[name]
    p={"compile":dict(kind="source",cpu=True,bindings=bindings,
                       hold=[f"../{upstream}/lanes-complete.json#plan","==",bindings[upstream]])}
    def training(k,n):
        return dict(kind="pilot" if n==12 else "train",python="py40" if name=="bridge30" else "py42",arm="priced",config=k,
                    seeds=list(IDS),updates=n,layout="direct",route="g"+policy.CELL.get(k,"77")+"-small",numeric=list(policy.numeric(k)),
                    needs=["compile","allow-"+k])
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
        if name=="anchor30" and k=="full64":
            p["fit"]=dict(kind="fit",cpu=True,needs=["signal-report","full64-report"])
    p["report"]=dict(kind="summary",cpu=True,after=list(p))
    return p


def jobs(root):
    DEV.full.jobs(root)
    old.historical(root)
    name=root.name
    deps={PREV[name],"scan30","rank29","rescue29","watch29"}
    if name!="anchor30":
        deps.add("anchor30")
    if name=="bridge30":
        deps.add("replay29")
        replay.jobs(root)
    bound={}
    for n in sorted(deps):
        d=root.parent/n
        h=sha(d/"plan.json")
        check(h==read(d/"registration.json")["plan"],"bound "+n)
        if n.endswith("29"):
            check(h==scan.prior(n),"signed input")
        else:
            for f in ("tools/rf_guard30.py","tools/rf_scan30.py","robofidelity/guard30.py"):
                check(sha(ROOT/f)==sha(d/"repo"/f),"source changed")
        bound[n]=h
    return design(name,bound)


def upstream(root,name):
    spec=read(root/"plan.json")["jobs"]["compile"]
    return external(root.parent/name,spec["bindings"][name])


def model(d,key):
    f=d/"runs"/key/"models.json"
    check(sha(f)==receipt(d,key)["models"],"model digest")
    return read(f)


def deployed(root):
    options={}
    if root.name in WARN:
        options["warning"]=model(upstream(root,"scan30"),"forecast")
    if root.name=="guard30":
        options["gain"]=model(upstream(root,"anchor30"),"fit")
    return options


def bridge(d):
    states=read(d/"lanes-complete.json")["states"]
    for k in ("rowcone","restored","legacy"):
        key="check-"+k
        if states[key]=="done":
            r=receipt(d,key)
            check(r["trace"]["eligible"] and r["same_verdict"] and r["different"]==0
                  and r["panels"]==576,"original full replay")
            mode,bits=replay.first.ARMS[k]
            return dict(eligible=True,reference=k,mode=mode,bits=bits,evidence=sha(d/f"receipts/{key}.json"))
    return dict(eligible=False,reason="no complete 4.0 repeat")


def allow(root):
    if root.name=="bridge30":
        return bridge(upstream(root,"replay29"))
    required=[]
    if root.name in WARN:
        required.append(("scan30","forecast"))
    if root.name=="guard30":
        required.append(("anchor30","fit"))
    models={}
    for name,key in required:
        d=upstream(root,name)
        if read(d/"lanes-complete.json")["states"][key]!="done":
            return dict(eligible=False,reason="missing "+name+"/"+key)
        models[key]=receipt(d,key)["models"]
    deployed(root)
    return dict(eligible=True,models=models)


def validate_trace(study,name,trace,log,events,models,n):
    check(set(trace["trajectory"])==set(map(str,IDS)) and len(trace["costs"])==n,"trace size")
    hist=Counter()
    for i,seed in enumerate(IDS):
        records=log[seed]
        traj=trace["trajectory"][str(seed)]
        check(len(records)==len(traj)==n,"policy history")
        plans,replayed=policy.replay(study,name,seed,records,models)
        check(replayed==events[seed],"decisions replay")
        for q,m,row,step in zip(plans,records,traj,trace["costs"],strict=True):
            check(hash_log(m)==row["metrics"],"unaltered learner telemetry")
            check(step["numeric"]==list(policy.numeric(name)),"tolerance applied")
            actual=step["quota"][i]
            check(actual==(q or step["proposed"][i]),"controller applied")
            hist[actual]+=1
        if study=="window30" and n==512:
            check(Counter(plans)=={128:384,256:64,512:64},"equal doses")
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
    klass=policy.policy(root.name,arm,model,logs,events)
    log=rf_wide.Pool.log
    def observe(pool,batch,stats):
        out=log(pool,batch,stats)
        for slot,r in zip(pool.slot,out,strict=True):
            seed=int(slot["seed"])
            check(len(logs[seed])+1==int(slot["update"]),"private observation lag")
            logs[seed].append(r.copy())
        return out
    tag=j["route"].split("-")[0]
    check(j["numeric"]==list(policy.numeric(arm)),"solver binding")
    setup=time.perf_counter()-begin
    with patch.object(rf_wide.Pool,"log",observe),patch.object(DEV.policy,"Demand",klass), \
            patch.dict(policy.old.router27.NUMERICS,{tag:policy.numeric(arm)}):
        rec=DEV.b.train(root,folder,j,layout="direct",route=j["route"],table=table)
    check(rec["trace"]==sha(folder/"trace.json"),"training receipt")
    trace=read(folder/"trace.json")
    hist=validate_trace(root.name,arm,trace,logs,events,model,j["updates"])
    check(rec["high"]==32*sum(a*b for a,b in hist.items()),"work")
    meta=read(folder/"physics.json")
    meta.update(numeric=j["numeric"],allocator=arm,method=root.name,precision_histogram=hist,positions_are_kernel_lanes=True)
    write(folder/"physics.json",meta)
    write(folder/"online.json",dict(history=logs,events=events))
    replays={tag:sum(q["tier"][tier]["requested"] for q in trace["costs"])
             for tier,tag in (("10","fine"),("2","coarse"))}
    check(sum(replays.values())==rec["replays"],"guard accounting")
    rec.update(fallback=replays,limit_flags=sum(q["reasons"]["4"] for q in trace["costs"]))
    rec.update(physics=sha(folder/"physics.json"),distribution=hist,calibration=source["costs"],
               online=sha(folder/"online.json"),setup_s=setup,
               activated=[s for s,v in events.items() if any(x["take"] for x in v)])
    if j["kind"]=="train":
        early={s:v[:12] for s,v in trace["trajectory"].items()}
        diffs=[]
        for i in (1,2):
            key=f"p{i}-{arm}"
            diffs.append(DEV.relay.mismatch(DEV.relay.tracefile(root/"runs"/key,receipt(root,key)),early))
        rec.update(exact_prefix=not any(diffs),pilot_first=diffs)
    return rec


def fit(root,folder):
    log=telemetry(root,"signal")["history"]
    x={s:policy.history(log[str(s)][:448]) for s in IDS}
    control={u:rates(rows(root,"signal",u)) for u in (*policy.CUTS,512)}
    end=rates(rows(root,"full64",512))
    delta={s:[a-b for a,b in zip(end[s],control[512][s],strict=True)] for s in IDS}
    models=policy.learn.fit_block(IDS,x,delta)
    y={s:policy.learn.predict(policy.learn.selected(models,s)["model"],x[s]) for s in IDS}
    write(folder/"models.json",models)
    d=upstream(root,"scan30")
    transfer=None
    if read(d/"lanes-complete.json")["states"]["forecast"]=="done":
        samples=[scan.sample(s,"signal",u,log[str(s)],control) for s in IDS for u in policy.CUTS]
        transfer=policy.metrics(samples,model(d,"forecast"))
    left,right=[receipt(root,k+"-report")["screen"]["by_id"] for k in ("signal","full64")]
    budget=read(ROOT/"data/review28/v24.json")["cases"]["B1"]["control"]["fall"]
    limit=policy.envelope(left,right,budget)
    write(folder/"comparison.json",dict(delta=delta,out_of_fold=y,transfer=transfer,signal_bound=limit))
    return dict(eligible=True,models=sha(folder/"models.json"),diagnostics=sha(folder/"comparison.json"))


def verify_routes(root,arm,reference,conditional):
    """Every conditional branch must reproduce the chosen matched full run per identity."""
    tr=receipt(root,arm)
    actual=DEV.relay.tracefile(root/"runs"/arm,tr)
    picks=set(tr["activated"])
    refs=[(reference,k,receipt(reference,k)) for k in ("signal","full64")]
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


def matched_effect(screen,ref):
    """Uniform subset of the same cardinality, expectation over all rosters, no timing inference."""
    treated=receipt(ref,"full64-report")["screen"]["by_id"]
    base=receipt(ref,"signal-report")["screen"]["by_id"]
    chosen=list(map(str,screen["activated"]))
    result={"number":len(chosen)}
    for i,(label,n) in enumerate((("strict",960),("fall",1152))):
        delta={s:100*(treated[s][i]-base[s][i])/n for s in base}
        actual=sum(delta[s] for s in chosen)/len(IDS)
        random=sum(delta.values())*len(chosen)/len(IDS)**2
        result[label]=dict(change_pp=actual,equal_count_random_pp=random,excess_pp=actual-random)
    return result


def outcome(root,j):
    k=j["source"]
    r=old.outcome(root,j)
    screen=r["screen"]
    record=receipt(root,k)
    check(screen["distribution"]==record["distribution"],"precision histogram")
    screen.update({key:record[key] for key in ("activated","fallback","limit_flags")})
    screen["numeric"]=record["job"]["numeric"]
    if root.name=="anchor30":
        if k in ("signal","random64"):
            other,u=("signal",512) if k=="signal" else ("uniform",448)
            match=prefix(root,k,upstream(root,"rank29"),other,u)
        else:
            u={"full64":448,"half64":448,"full128":384,"front64":256}[k]
            match=prefix(root,k,root,"signal",u)
        screen["prefix_comparison"]=match
        r["eligible"]=r["eligible"] and match["eligible"]
    if root.name=="guard30":
        ref=upstream(root,"anchor30")
        ok=verify_routes(root,k,ref,screen)
        r["eligible"]=r["eligible"] and ok
        if ok:
            screen["matched_effect"]=matched_effect(screen,ref)
    if root.name in WARN:
        m=receipt(upstream(root,"scan30"),"forecast")
        screen["fit_seconds"]=m["seconds"]
        screen["training_reference_seconds"]=sum(m["source_wall_s"].values())
        screen["decisions"]=telemetry(root,k)["events"]
    if root.name=="guard30":
        ref=upstream(root,"anchor30")
        screen["paired_calibration_s"]=receipt(ref,"fit")["seconds"]+sum(
            receipt(ref,a+"-report")["wall_s"] for a in ("signal","full64"))
    screen["setup_s"]=max(record["setup_s"],record["started_worker"]-record["started"])
    start=r["t6"]
    elapsed=None if start is None else start+screen["setup_s"]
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
    paired={}
    for arm in policy.ARMS[root.name]:
        k=arm+"-report"
        if st[k] in ("done","negative"):
            z=read(root/f"receipts/{k}.json")
            check(z["plan"]==sha(root/"plan.json") and z["id"]==k and z["eligible"]==(st[k]=="done"),"report")
            reports[arm]=z["screen"]
    for name,v in reports.items():
        if not v["repeatable"]:
            continue
        refs=[]
        key=policy.REFERENCE.get(root.name)
        if key and key!=name and key in reports and reports[key]["repeatable"]:
            refs.append((root,key))
        if name.startswith("price"):
            refs.extend((upstream(root,"rescue29"),k) for k in ("control","tight"))
        elif name=="random64" and st["full64-report"]=="done":
            refs.append((root,"full64"))
        elif root.name not in ("anchor30","bridge30"):
            d=upstream(root,"anchor30")
            for k in ("signal","full64"):
                if read(d/"lanes-complete.json")["states"][k+"-report"]=="done":
                    refs.append((d,k))
        paired[name]={d.name+"/"+k:old.contrast(v,receipt(d,k+"-report")["screen"]) for d,k in refs}
    return dict(eligible=all(s=="done" for s in st.values()),states=st,measured=reports,paired=paired,
                formal_speedup=None,scope="D54 development only, one cohort. B2 not frozen.")


def measure(root,folder,job):
    kind=job["kind"]
    if kind=="source":
        return old.measure(root,folder,job)
    if kind=="allow":
        return allow(root)
    if kind in ("pilot","train"):
        if root.name=="bridge30":
            gate=receipt(root,"allow-"+job["config"])
            with origin.corrections(gate["mode"]) as tags,drift.flags("40",gate["bits"]):
                result=train(root,folder,job)
            return dict(**result,corrections=tags,reference=gate["reference"])
        return train(root,folder,job)
    if kind=="gate":
        return old.gate(root,job)
    if kind=="judge":
        return DEV.full.judge(root,folder,job)
    if kind=="fit":
        return fit(root,folder)
    if kind=="outcome":
        r=outcome(root,job)
        write(folder/"comparison.json",r["screen"])
        return r
    check(kind=="summary","guard stage")
    report=summary(root,job)
    write(folder/"comparison.json",report)
    return report
