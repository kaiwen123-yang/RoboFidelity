"""Fresh development cohorts. The first V3 layout establishes the reference, never an exact-repeat claim."""
from __future__ import annotations

from pathlib import Path
import json
import subprocess
import sys
import time
from unittest.mock import patch

from tools import rf_anchor27 as v3, rf_report23 as old, rf_long26 as fixed
from tools.rf_pool import check, read, write, sha
from tools.rf_reconcile26 import STEPS, score, timeline
from tools.rf_drift29 import receipt

ROOT = Path(__file__).resolve().parents[1]
NEW = {k:tuple(range(2738001+100*k,2738025+100*k)) for k in (1,2)}
LAYOUTS = {"roster02":(1,"V24"), "shared02":(1,"B1"), "single02":(1,"B0"),
           "second02":(2,"V24"), "repeat02":(2,"B1"), "alone02":(2,"B0")}


def source(block):
    return {1:"roster02",2:"second02"}[block]


def design(block,mode):
    with patch.object(v3,"IDS",NEW[block]),patch.object(v3,"ANCHOR",source(block)):
        tasks = v3.design(mode)
    for j in tasks.values():
        j["cohort"] = block
    return tasks


def jobs(root):
    # Keep the original integrity checks for the frozen V3/evaluator programs, not its old identities.
    v3.validate(root)
    block,mode = LAYOUTS[root.name]
    tasks = design(block,mode)
    if mode!="V24":
        path=root.parent/source(block)
        plan=sha(path/"plan.json")
        check(read(path/"registration.json")["plan"]==plan,"new V3 source")
        tasks[mode]["reference_plan"]=plan
    return tasks


def verified_source(base,block,plan):
    root = base/source(block)
    check(sha(root/"plan.json")==read(root/"lanes-complete.json")["plan"]==plan,"V3 source")
    entry = receipt(root,"V24")
    path = root/"runs/V24/identities.json"
    check(entry["index"]==sha(path) and entry["job"]["seeds"]==list(NEW[block]),"reference")
    return read(path)


def ledger(work,groups):
    from tools.rf_cross_bench import signature
    models={}
    for i,seeds in enumerate(groups):
        parent = work/f"p{i}"
        for seed in seeds:
            s=str(seed)
            folder=parent/s
            initial=read(folder/"start.json")
            log=[json.loads(r) for r in (folder/"progress.jsonl").read_bytes().splitlines()]
            check(len(log)==512 and s not in models,"private updates")
            models[s]=dict(initial=initial["initial_sha256"],schedule=initial["schedule_sha256"],
                           trace=[old.digest({k:row[k] for k in old.FIELDS}) for row in log],
                           snapshots={str(u):signature(folder/f"update-{u:06d}.pt") for u in STEPS},
                           warnings=sum(row["counts"]["warn_any"] for row in log))
    check(len(models)==24,"complete roster")
    return models


def train(root,folder,j):
    block=j["cohort"]
    target = None if j["layout"]=="V24" else verified_source(root.parent,block,j["reference_plan"])
    original = v3.trace

    def audit(work,ref,groups):
        current=ledger(work,groups)
        write(folder/"identities.json",current)
        # This verifies byte bindings, logs and clocks even for the first layout.
        # A second independently trained layout is required for cross-layout evidence.
        result=original(work,current if ref is None else ref,groups)
        result["compared_to_another_layout"]=ref is not None
        if ref is None:
            result["exact"]=None
        else:
            match=old.compare(ref,current)
            check(match["exact"]==result["exact"],"V3 trace comparison")
            result["layout_comparison"]=match
        return dict(**result,index=sha(folder/"identities.json"))

    with patch.object(v3,"IDS",NEW[block]),patch.object(v3,"validate",lambda _: target), \
            patch.object(v3,"trace",audit):
        return v3.train(root,folder,j)


def judge(root,folder,j):
    mode,u,block=j["source"],j["step"],j["cohort"]
    tr=receipt(root,mode)
    run=root/"runs"/mode/"workers"
    check(tr["job"]["seeds"]==list(NEW[block]) and fixed.evaluation_mode(root)=="captured",
          "independent examination")
    out=folder/"scores.json"
    tic=time.perf_counter()
    subprocess.run([sys.executable,"-B","-u",str(ROOT/"tools/rf_e26.py"),str(run),str(out),
                    "captured",str(u),*map(str,NEW[block])],check=True)
    returned=time.time()
    duration=time.perf_counter()-tic
    panel=read(out)
    raw=folder/"scores-rows.json"
    from tools.rf_wide_eval import reduce, PIN
    check(panel["judge"]==PIN and panel["raw"]==sha(raw) and panel["mode"]=="captured"
          and panel["physics_ms"]==.2 and panel["mjwarp"]=="4.0.0","judge contract")
    data=read(raw)
    check(len(data["rows"])==72 and data["physics_steps"]==27648*60000 and
          reduce(data)==panel["rows"],"raw panel coverage")
    for r in panel["rows"]:
        score(r)
        check(r["update"]==u and tr["checkpoints"][str(r["seed"])][str(u)]==r["checkpoint"],
              "wrong snapshot")
    check(sorted(r["seed"] for r in panel["rows"])==list(NEW[block]),"identities")
    different=None
    if mode!="V24":
        peer=root.parent/source(block)
        k=f"V24-u{u}"
        record=receipt(peer,k)
        f=peer/"runs"/k/"scores-rows.json"
        check(record["raw"]==sha(f),"V24 panel identity")
        def norm(x):
            return {(r["seed"],r["panel"]):fixed.normalized(r) for r in x["rows"]}
        a,b=norm(read(f)),norm(data)
        check(a.keys()==b.keys() and len(a)==72,"paired cases")
        different=[list(key) for key in a if a[key]!=b[key]]
    return dict(eligible=True,rows=panel["rows"],raw=sha(raw),score_sha256=sha(out),returned=returned,
                clock={str(i):returned-tr["started_worker"] for i in NEW[block]},loop_s=panel["loop_s"],
                mode="captured",judge_s=duration,different=different)


def summarize(root,j):
    key=j["source"]
    tr=receipt(root,key)
    records=[receipt(root,k) for k in j["needs"][1:]]
    check([r["job"]["step"] for r in records]==list(STEPS),"all eight exams")
    clock=[r["returned"] for r in records]
    check(all(y>x for x,y in zip([tr["started_worker"]+tr["train_s"]]+clock[:-1],clock,strict=True)),
          "exam order")
    rows={v["job"]["step"]:{p["seed"]:p for p in v["rows"]} for v in records}
    elapsed={(v["job"]["step"],int(s)):t for v in records for s,t in v["clock"].items()}
    result=timeline(rows,elapsed)
    hits=sorted(t for _,t in result["confirmations"].values())
    differences=None if key=="V24" else sum(len(v["different"]) for v in records)
    n=len(hits)
    full=max(elapsed.values())
    totals={k:sum(v[k] for v in rows[512].values())
            for k in ("strict","fall","joint_limit","nonfinite","warnings")}
    # A missed target retains its measured denominator and has no delivery time.
    return dict(eligible=key=="V24" or (tr["exact"] and differences==0), **result,
                final=rows[512],control=totals,n=n,target=6,
                t6=hits[5] if n>=6 else None,wall_s=full,rate=3600*n/full,train_s=tr["train_s"],
                workload=tr["work"],judge_s=sum(v["judge_s"] for v in records),
                implementation_exact=tr["exact"],different_rows=differences,
                first_trace_difference=tr["first"],formal_speedup=None)


def measure(root,folder,job):
    if job["kind"]=="v3":
        return train(root,folder,job)
    if job["kind"]=="judge":
        return judge(root,folder,job)
    check(job["kind"]=="report","V3 job")
    result=summarize(root,job)
    write(folder/"comparison.json",result)
    return result
