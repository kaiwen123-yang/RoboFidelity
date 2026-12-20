"""Test whether two-front-knee sensitivity transfers beyond 8015. No GPU, training or controller changes."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_visual_diagnosis import rollout
from tools.rf_world_state import check,load,save,digest
from tools.rf_behavior_campaign import DISCOVERY,label,seeds
from tools.rf_behavior_admission import DESIGN

RULES=("det","sample_front","sample_rest")


def cases():
    return [(label(b,m),s,k) for b in range(2) for m in DISCOVERY for s in seeds(b) for k in RULES]


def plan(root):
    base=root/"behave18"
    check(digest(base/"design.json")==DESIGN,"campaign")
    return dict(schema="rf.go2.channels.1",command_seed=8015,noise=71051,decisions=600,dt=.02,
                worlds=32,jobs=len(cases()),rules=RULES,screen_design=DESIGN,
                scripts={k:digest(ROOT/"tools"/k) for k in ("rf_go2_channels.py","rf_policy_rollout.py","rf_visual_diagnosis.py")},
                question="Does changing only the front knees reduce falls vs both deterministic and other-ten sampling?",
                unit="paired training seed within method, descriptive diagnostic only")


def run(root,job):
    w,s,k=job
    base=root/"behave18"
    folder=root/"audit20/channels"
    dest=folder/f"{w}-{s}-{k}.json"
    rec=load(base/"records"/(w+".json"))
    expected=rec["learners"][str(s)]["checkpoints"]["512"]["checkpoint"]
    check(rec["design"]==DESIGN and rec["clock"]["rc"]==0 and rec["total_decisions"]==67108864,"train")
    if not dest.is_file():
        start=time.time()
        old=root/"audit20/screen.json"
        reuse=old.exists() and w in ("c01-high","c01-N_event") and s==941003 and k=="det"
        if reuse:
            row,=[r for r in load(old)["results"] if r["name"]==w]
        else:
            row,_=rollout(root,w,s,k)
        row.update(policy_seed=s,source=digest(folder/"plan.json"),reused_video=reuse,seconds=time.time()-start)
        save(dest,row)
    row=load(dest)
    check(row["source"]==digest(folder/"plan.json") and row["checkpoint"]==expected
          and row["policy_seed"]==s and row["name"]==w and row["rule"]==k and
          row["seed"]==(None if k=="det" else 71051) and len(row["bits"])==len(row["first"])==32 and
          all(0<=v<=600 for v in row["first"]) and
          row["fell"]==sum(bool(v&3) for v in row["bits"]),"channel identity")
    return row


def summarize(rows):
    seeds_by_wave={}
    for row in rows:
        seeds_by_wave.setdefault(row["name"],{}).setdefault(row["policy_seed"],{})[row["rule"]]=row
    result={}
    for w,group in sorted(seeds_by_wave.items()):
        if len(group)!=8 or not all(set(v)==set(RULES) for v in group.values()):continue
        for d in group.values():
            check(len({r["initial_obs"] for r in d.values()})==1 and
                  d["sample_front"]["noise_sha256"]==d["sample_rest"]["noise_sha256"],"unpaired")
        result[w]=dict(falls={k:sum(v[k]["fell"] for v in group.values()) for k in RULES},
            warnings={k:sum(v[k]["warnings"] for v in group.values()) for k in RULES},
            limits={k:sum(v[k]["joint"] for v in group.values()) for k in RULES},
            before_restart={k:sum(v[k]["before_restart"] for v in group.values()) for k in RULES},
            seeds={s:{k:v[k]["fell"] for k in RULES} for s,v in group.items()})
    return result


def execute(root,count):
    folder=root/"audit20/channels"
    folder.mkdir(exist_ok=True)
    with (folder/"process.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=folder/"plan.json"
        if not manifest.exists():save(manifest,plan(root))
        check(load(manifest)==json.loads(json.dumps(plan(root))),"changed plan")
        jobs=cases()
        done={};attempts={j:0 for j in jobs}
        with ProcessPoolExecutor(max_workers=count) as pool:
            while len(done)<len(jobs):
                ready=[j for j in jobs if j not in done and attempts[j]<2 and
                       (root/"behave18/records"/(j[0]+".json")).is_file()]
                if not ready:
                    check(not any(attempts[j]>=2 for j in jobs if j not in done),"persistent failure")
                    check(not (root/"log/rfb_resume.rc").exists(),"missing screened training")
                    time.sleep(20)
                    continue
                batch={pool.submit(run,root,j):j for j in ready}
                for future in as_completed(batch):
                    j=batch[future]
                    attempts[j]+=1
                    try:done[j]=future.result()
                    except Exception:
                        traceback.print_exc()
                        continue
                    print(time.time(),len(done),*j,done[j]["fell"],flush=True)
                    if len(done)%12==0:
                        summary=summarize(done.values())
                        tmp=folder/"progress.tmp"
                        tmp.write_text(json.dumps(dict(done=len(done),waves=summary),sort_keys=True))
                        tmp.replace(folder/"progress.json")
        summary=summarize(done.values())
        check(len(summary)==26 and len(done)==624,"coverage")
        report=dict(design=load(manifest),waves=summary,rows=[done[j] for j in jobs])
        path=folder/"channels.json"
        if not path.exists():save(path,report)
        check(load(path)==json.loads(json.dumps(report)),"final repeat")
        print("complete",digest(path),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--workers",type=int,default=14)
    a=cli.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1" and os.getenv("CODEX_HOOK")=="0","CPU")
    execute(a.root.resolve(),a.workers)
