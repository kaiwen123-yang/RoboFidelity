"""Direct 512-update graph validation, paired 0.2/0.4 ms fixed-physics challengers, full egress through E12."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_pool import check,sha,read,write
from tools.rf_reconcile26 import GPU,STEPS,signature,score,timeline
from tools import rf_e26

EVAL="a110133161dab8f80a8105098a082bd13ff089e235c9e08430419509906b9e1e"
ENGINE="4049f1d94ef6e1fb4c1f6b4f951468a2af582b48416e487ff4aa84d4f5ee5758"


def design():
    tasks={}
    for b in (1,2):
        seeds=list(range(2319001+(b-1)*24,2319025+(b-1)*24))
        for dt in ((2,4) if b==1 else (4,2)):
            k=f"graph-{b}-{dt}"
            tasks[k]=dict(kind="train",block=b,dt=dt/10,seeds=seeds,anchor=f"b{b}-tile02")
            tests=[]
            for u in STEPS:
                key=f"{k}-u{u}"
                tasks[key]=dict(kind="judge",python="py40",source=k,step=u,needs=[k])
                tests.append(key)
            tasks[k+"-report"]=dict(kind="report",cpu=True,python="py40",source=k,needs=[k,*tests])
    return tasks


def jobs(root):
    base=root.parent
    check(sha(base/"e26/plan.json")==EVAL and sha(base/"long23/plan.json")==GPU,"sources")
    p=base/"engine26"
    check(sha(p/"plan.json")==ENGINE==read(p/"lanes-complete.json")["plan"],"engine source")
    for b in (1,2):
        for dt in (2,4):
            rec=read(p/f"receipts/g{b}-{dt}-compare.json")
            check(rec["eligible"] and rec["plan"]==ENGINE and rec["comparison"]["unequal"]==0 and
                  rec["wall_ratio"]>1 and rec["warning_actions"]==[0,0],"short graph condition")
        for m in ("graph","eager"):
            z=read(p/f"receipts/m{b}-2-{m}.json")
            check(z["eligible"] and z["plan"]==ENGINE and not z["comparison"]["first"],"migration condition")
    return design()


def train_worker(dest,dt,seeds):
    from tools import rf_wide as wide
    from robofidelity import graph26
    check(len(seeds)==24 and len(set(seeds))==24 and dt in (.2,.4),"configuration")
    a=SimpleNamespace(out=dest,arm="graph26",device="cuda",seeds=seeds,slots=24,worlds=512,
        dt=dt,tolerance=1e-8,integrator="euler",determinism="constraint",iterations=0,soft_ms=0.,
        stack="4.2.0",allow_slow=False,nconmax=32,first_save=64,save_every=64,snapshot_every=64,
        updates=512,stop_after=0,threads=1,audit_state=True,resume=False,reverse_order=False)
    orig=wide.Pool.__init__
    sessions=[]
    def install(p,*args,**kwargs):
        orig(p,*args,**kwargs)
        graph26.install(p)
        sessions.append(p)
    with patch.object(wide.Pool,"__init__",install):
        wide.main(a)
    check(len(sessions)==1 and len(sessions[0].replays)==3 and all(
        z.graph is not None and z.calls==512*32 for z in sessions[0].replays),"graph replay count")


def train(root,folder,job):
    original=root.parent/"long23"
    k=job["anchor"]
    source=read(original/"receipts"/(k+".json"))
    check(source["plan"]==GPU and source["verified"] and source["job"]["seeds"]==job["seeds"],"identity")
    audit=read(original/"audit"/(k+".json"))
    check(audit["receipt"]==sha(original/"receipts"/(k+".json")),"anchor audit")
    dst=folder/"workers"
    started=time.time()
    then=time.perf_counter()
    subprocess.run([sys.executable,"-B","-u",__file__,str(dst),str(job["dt"]),*map(str,job["seeds"])],check=True)
    elapsed=time.perf_counter()-then
    complete=read(dst/"complete.json")
    spec=read(dst/"run.json")
    check(spec["versions"][:2]==["4.2.0","4.2.0"] and spec["worlds"]==12288 and spec["single_kernel_solve"]
          and spec["arguments"]["dt"]==job["dt"] and spec["arguments"]["arm"]=="graph26","plant")
    check(complete["run"]==sha(dst/"run.json") and complete["blocks"]==sha(dst/"blocks.jsonl")
          and complete["updates"]==512 and not complete["resumed"],"clock")
    rows=[json.loads(s) for s in (dst/"blocks.jsonl").read_bytes().splitlines()]
    check(len(rows)==512,"length")
    drift={}
    checkpoints={}
    safety={}
    for i,s in enumerate(job["seeds"]):
        seed=str(s)
        old=audit["models"][seed]
        entry=read(dst/seed/"start.json")
        check(entry["initial_sha256"]==old["initial"] and entry["schedule_sha256"]==old["schedule"],
              "different initialization")
        checkpoints[seed]={}
        for u,row in enumerate(rows,1):
            x=row["lanes"][i]
            check(row["tick"]==u and x["seed"]==s and x["update"]==u,"counter")
            match=signature({key:v for key,v in x.items() if key!="checkpoint"})==old["trace"][u-1]
            if not match:
                drift.setdefault(seed,dict(step=u,field="training"))
            if u in STEPS:
                rec=x["checkpoint"]
                ck=dst/seed/f"update-{u:06d}.pt"
                check(sha(ck)==rec["sha256"] and len(rec["identity"])==7,"checkpoint")
                checkpoints[seed][str(u)]=rec["sha256"]
                for name,v in rec["identity"].items():
                    if old["snapshots"][str(u)][name]!=v:
                        drift.setdefault(seed,dict(step=u,field=name))
        safety[seed]=complete["learners"][seed]["totals"]
    # A difference is a scientific finding. Evaluate every available model even when the trace differs.
    return dict(eligible=True,started_worker=started,train_s=elapsed,work=201326592,
                safety=safety,first=drift,same_physics=job["dt"]==.2,exact=not drift,
                checkpoints=checkpoints,spent=complete["spent"],loop_s=complete["loop_s"],blocks=complete["blocks"])


def evaluation_mode(root):
    old=root.parent/"e26"
    end=read(old/"lanes-complete.json")
    check(end["plan"]==sha(old/"plan.json")==EVAL,"unverified judge handoff")
    if end["states"]["select"]!="done":
        return "prior8"
    r=read(old/"receipts/select.json")
    check(r["plan"]==EVAL and r["eligible"] and r["selected"] in rf_e26.MODES,"mode")
    check(sha(old/"repo/tools/rf_e26.py")==sha(ROOT/"tools/rf_e26.py"),"judge deployment changed")
    return r["selected"]


def normalized(row):
    return signature({k:v for k,v in row.items() if k not in ("method","checkpoint")})


def judge(root,folder,job):
    name=job["source"]
    tr=read(root/"receipts"/(name+".json"))
    u=job["step"]
    run=root/"runs"/name/"workers"
    method=evaluation_mode(root)
    seeds=tr["job"]["seeds"]
    width=8 if method=="prior8" else 24
    tic=time.perf_counter()
    actual={}
    summaries=[]
    dt={}
    recorded=[]
    for start in range(0,24,width):
        ids=seeds[start:start+width]
        out=folder/f"group{start}.json"
        cmd=([sys.executable,"-B","-u",str(ROOT/"tools/rf_worker23.py"),"judge",str(run),str(out),str(u)]
             if width==8 else [sys.executable,"-B","-u",str(ROOT/"tools/rf_e26.py"),str(run),str(out),method,str(u)])
        subprocess.run([*cmd,*map(str,ids)],check=True)
        ended=time.time()
        r=read(out)
        raw=out.with_name(out.stem+"-rows.json")
        check(sha(raw)==r["raw"] and r["physics_ms"]==.2 and r["mjwarp"]=="4.0.0","judge")
        for row in read(raw)["rows"]:
            check(row["seed"] in ids and row["update"]==u,"wrong actor")
            key=row["seed"],row["panel"]
            check(key not in actual,"duplicate panel")
            actual[key]=normalized(row)
        for z in r["rows"]:
            score(z)
            check(z["checkpoint"]==tr["checkpoints"][str(z["seed"])][str(u)],"changed checkpoint")
            dt[str(z["seed"])]=ended-tr["started_worker"]
        summaries.extend(r["rows"])
        recorded.append(dict(score=sha(out),raw=sha(raw),loop_s=r["loop_s"],returned=ended))
    elapsed=time.perf_counter()-tic
    check(len(actual)==72 and len(summaries)==24 and sorted(x["seed"] for x in summaries)==seeds,"coverage")
    orig=root.parent/"long23"
    expected={}
    for i in range(3):
        k=f"{tr['job']['anchor']}-e{u}-{i}"
        p=orig/"eval"/(k+"-rows.json")
        check(sha(p)==read(orig/"receipts"/(k+".json"))["raw"],"original raw")
        for row in read(p)["rows"]:
            expected[row["seed"],row["panel"]]=normalized(row)
    check(actual.keys()==expected.keys(),"panel IDs")
    differences=[k for k in expected if expected[k]!=actual[k]]
    return dict(eligible=True,rows=summaries,clock=dt,mode=method,recorded=recorded,
                judge_s=elapsed,matches=72-len(differences),first=differences[:1])


def summarize(root,job):
    tr=read(root/"receipts"/(job["source"]+".json"))
    records=[read(root/"receipts"/(k+".json")) for k in job["needs"][1:]]
    check([r["job"]["step"] for r in records]==list(STEPS) and len({r["mode"] for r in records})==1,"schedule")
    rows={r["job"]["step"]:{v["seed"]:v for v in r["rows"]} for r in records}
    clocks={(r["job"]["step"],int(s)):z for r in records for s,z in r["clock"].items()}
    curve=timeline(rows,clocks)
    same=all(r["matches"]==72 for r in records)
    confirmed=sorted(t for u,t in curve["confirmations"].values())
    k=len(confirmed)
    full=max(clocks.values())
    return dict(eligible=not tr["same_physics"] or (same and tr["exact"]),mode=records[0]["mode"],
                **curve,n=k,deliveries=confirmed,wall_s=full,train_s=tr["train_s"],
                judge_s=sum(r["judge_s"] for r in records),rate=3600*k/full,
                final=rows[512],first_state=tr["first"],same_raw=same,matched=sum(r["matches"] for r in records),
                scope="Retrospective 512 updates then 8 complete E12 panels. An approximate physics arm needs independent quality guards.")


def measure(root,folder,job):
    if job["kind"]=="train":
        return train(root,folder,job)
    if job["kind"]=="judge":
        return judge(root,folder,job)
    return summarize(root,job)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0","isolation")
    path,dt,*seeds=sys.argv[1:]
    train_worker(Path(path),float(dt),list(map(int,seeds)))
