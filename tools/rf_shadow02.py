"""One-action paired probes on the cross02 roster with exact finite-population variance audits."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch
import time

from robofidelity import shadow02 as policy
from tools import rf_cross02 as full
from tools.rf_drift29 import receipt
from tools.rf_pool import read,write,check,sha

ROOT=Path(__file__).resolve().parents[1]
PRIOR="6257538d7618fe5fb2f3a59ab9d21b397fd8899e3451d6fb1c766a5ad82478f5"
ARMS=tuple(policy.RULES)


def design():
    def cpu(kind,r,**kw):
        return dict(kind=kind,robot=r,cpu=True,python="py42",**kw)
    plan={}
    for r in full.ROBOTS:
        plan["check-"+r]=cpu("check",r,seed=full.SEEDS[0]-1,
            hold=["../cross02/lanes-complete.json#plan","==",PRIOR])
    for block in range(2):
        ids=full.SEEDS[block*12:block*12+12]
        for i,s in enumerate(ids):
            order=ARMS[i%len(ARMS):]+ARMS[:i%len(ARMS)]
            for arm in (order if not block else order[::-1]):
                for r in full.ROBOTS:
                    plan[f"{r}-{s}-{arm}"]=cpu("train",r,seed=s,arm=arm,updates=512,
                        panels=list(full.SCENES),needs=["check-"+r])
            for r in full.ROBOTS:
                plan[f"pair-{r}-{s}"]=cpu("pair",r,seed=s,needs=[f"{r}-{s}-{k}" for k in ARMS])
        for r in full.ROBOTS:
            plan[f"summary-{block}-{r}"]=cpu("summary",r,seeds=list(ids),
                after=[f"pair-{r}-{s}" for s in ids])
    plan["report"]=cpu("report","both",after=list(plan))
    return plan


def jobs(root):
    ref=root.parent/"cross02"
    check(sha(ref/"plan.json")==read(ref/"registration.json")["plan"]==PRIOR,"source")
    check(full.design()==read(ref/"registration.json")["jobs"],"same cohort")
    for src in ("tools/rf_cross02.py","robofidelity/credit02.py","robofidelity/trigger27.py",
                "robofidelity/cross22.py","robofidelity/platform26.py"):
        check(sha(ROOT/src)==sha(ref/"repo"/src),"old implementation changed")
    return design()


def branch(lib,folder,robot,seed,arm,updates):
    before=time.perf_counter()
    diag=(1,6) if updates==6 else full.POINTS if arm=="neutral" else ()
    with policy.Probes(arm,updates==6,diag).install() as p:
        result=full.run(lib,folder,robot,seed,policy.RULES[arm],updates)
        info=p.describe()
        write(folder/"probe.json",dict(per_update=p.history,summary=info))
    check(info["extra_steps"]==updates*80 and result["work"]["fine"]==updates*128 and
          result["work"]["steps"]==updates*6400 and len(info["census"])==4*len(diag),
          "the correct probe cost is extra")
    return dict(**result,probes=info,audit_file=sha(folder/"probe.json"),
                including_setup_s=time.perf_counter()-before)


def identical(a,b):
    return (a["requests"]==b["requests"] and a["initial"]==b["initial"] and
            a["progress"]==b["progress"] and a["points"].keys()==b["points"].keys() and
            all(a["points"][k]["identity"]==b["points"][k]["identity"] for k in a["points"]))


def validate(lib,folder,j):
    r,s=j["robot"],j["seed"]
    original=full.run(lib,folder/"prior",r,s,"random",6)
    base=branch(lib,folder/"neutral",r,s,"neutral",6)
    a,b=[branch(lib,folder/k,r,s,"paired",6) for k in ("a","b")]
    check(a["prefix"]==b["prefix"]==base["prefix"]==original["prefix"],"unaffected prefix")
    return dict(eligible=identical(base,original) and identical(a,b) and
                a["final_credit"]==b["final_credit"] and all(q["probes"]["matched_high"]==48 for q in (a,b,base)),
                aligned_with_reference=identical(base,original),same_repetition=identical(a,b),
                diagnostics=base["probes"])


def pair(root,j):
    r,s=j["robot"],j["seed"]
    controls=root.parent/"cross02"
    comparison=receipt(controls,f"train-{r}-{s}-random")
    outcomes={}
    for k in j["needs"]:
        v=receipt(root,k)
        arm=v["job"]["arm"]
        check(v["job"]["seed"]==s and v["job"]["robot"]==r and
              v["initial"]==comparison["initial"] and v["prefix"]==comparison["prefix"]
              and v["audit_file"]==sha(root/"runs"/k/"probe.json") and
              v["requests"]==sha(root/"runs"/k/"requests.bin"),"independent pairing")
        check(all(z["rng"]==comparison["points"][u]["rng"] for u,z in v["points"].items()),"same noise")
        if arm=="neutral":
            check(identical(v,comparison) and v["terminal"]==comparison["terminal"],"shadow altered learner")
        check([p["strength"] for p in v["terminal"]]==[p["strength"] for p in comparison["terminal"]],
              "same test scenarios")
        metrics=[full.old.prior.collapse(r,v["terminal"][i:i+2])[0] for i in (0,2)]
        outcomes[arm]=dict(success=sum(z["success"] for z in metrics),unsafe=sum(z["unsafe"] for z in metrics),
                           train_s=v["train_s"],extra_steps=v["probes"]["extra_steps"],probe_s=v["probes"]["probe_s"])
    for arm in ("signed","physical","mixed","fixed1","fixed2","stable","random"):
        v=receipt(controls,f"train-{r}-{s}-{arm}")
        check(v["initial"]==comparison["initial"] and v["plan"]==PRIOR,"old arm identity")
        metrics=[full.old.prior.collapse(r,v["terminal"][i:i+2])[0] for i in (0,2)]
        outcomes["old-"+arm]=dict(success=sum(z["success"] for z in metrics),
                                   unsafe=sum(z["unsafe"] for z in metrics),train_s=v["train_s"])
    audit=receipt(root,f"{r}-{s}-neutral")["probes"]
    return dict(eligible=True,by_arm=outcomes,census=audit["census"],formal_speedup=None)


def summary(root,j):
    records=[receipt(root,k) for k in j["after"]]
    check([q["job"]["seed"] for q in records]==j["seeds"] and len(records)==12,"development block")
    def values(a,f):
        return [[100*r["by_arm"][a][f]/192 for r in records]]
    results={}
    for arm in ("paired","conservative"):
        for b in records[0]["by_arm"]:
            if arm==b:
                continue
            results[arm+"-vs-"+b]={k:full.stats.summary(values(b,k),values(arm,k))
                                   for k in ("success","unsafe")}
    by_update={}
    for u in full.POINTS:
        entries=[v for q in records for v in q["census"] if v["update"]==u]
        check(len(entries)==48,"one census per 8-action segment")
        totals={k:sum(v[k] for v in entries) for k in ("independent","paired","target_energy")}
        by_update[str(u)]=dict(**totals,paired_lower=sum(v["paired"]<v["independent"] for v in entries))
    return dict(eligible=True,identity_count=12,paired_pp=results,variance_sums=by_update,
                audit_windows_per_age=48,formal_speedup=None)


def measure(root,folder,j):
    kind=j["kind"]
    if kind=="pair":
        return pair(root,j)
    if kind in ("summary","report"):
        states={k:read(root/f"state/{k}.json")["state"] for k in j["after"]}
        missing={k:v for k,v in states.items() if v!="done"}
        if kind=="summary":
            r=dict(eligible=False,missing=missing) if missing else summary(root,j)
        else:
            r=dict(eligible=not missing,missing=missing,formal_speedup=None,
                   blocks={k:read(root/"runs"/k/"comparison.json") for k,v in states.items()
                           if k.startswith("summary-") and v=="done"})
        write(folder/"comparison.json",r)
        return r
    from robofidelity import cross22 as lib,platform26
    lib.t.set_num_threads(1)
    law=platform26.residual()
    with patch.object(lib,"Task",law):
        if kind=="check":
            return validate(lib,folder,j)
        check(kind=="train" and tuple(j["panels"])==full.SCENES and j["updates"]==512,"full training")
        robot,s=j["robot"],j["seed"]
        r=branch(lib,folder,robot,s,j["arm"],512)
        actor=full.old.actor(lib,robot,s,full.old.prior.load(lib,folder/"u512.pt",r["points"]["512"]))
        terminal=full.old.panel(lib,robot,actor,law,full.SCENES)
        return dict(eligible=True,terminal=terminal,**r)
