"""Disentangle event priority from how remaining seats are filled. Replay only."""
import json
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import os
import numpy as np
from rf_go2_persistence import read_panel, SHARED, learn, top
from tools.rf_world_state import load,digest,check
from tools.rf_behavior_snapshot import estimate


def compare(data,axis,step):
    tr=[r for r in data if r[0]==axis and r[2]==step and r[1].startswith("c01")]
    te=[r for r in data if r[0]==axis and r[2]==step and r[1].startswith("c02")]
    check(len(tr)==len(te)==96,"samples")
    tail=learn(tr,te)[:,:,:,2]
    rng=np.random.default_rng(20261220)
    rows=[]
    for j,(_,w,_,s,x,y,masks,ct) in enumerate(te):
        event=(2*x[:,0]+x[:,1]).reshape(20,16)
        low=y[:,0,0].reshape(20,16)
        high=y[:,1,0].reshape(20,16)
        a,b=masks["event"],masks["guard"]
        same=(np.sort(np.where(a,event,-1),1)==np.sort(np.where(b,event,-1),1)).all(1)
        check(bool(same.all()),"priority class differs")
        cap=event>0
        jitter=rng.random((20,16))
        blocked=cap&a
        scores=tail[j]
        # Fix the exact event identities selected by event. Only the spare seats move.
        replace=top(np.where(blocked,np.inf,np.where(cap,-np.inf,scores)),4)
        protected=blocked.copy()
        for k in range(20):
            free=4-int(blocked[k].sum())
            seats=np.flatnonzero(~cap[k])
            expensive=seats[np.argsort(-scores[k,seats],kind="stable")[:free//2]]
            protected[k,expensive]=True
            left=np.flatnonzero(~cap[k]&~protected[k])
            protected[k,left[np.argsort(-jitter[k,left])[:free-len(expensive)]]]=True
        candidates=dict(event=a,guard=b,guard_fill=(a&cap)|(b&~cap),guard_tie=(b&cap)|(a&~cap),
                        tail_fill=replace,half_random=protected,td=masks["td"],outcome=masks["outcome"])
        check(all((m.sum(1)==4).all() for m in candidates.values()),"quota")
        costs={name:float(np.where(m,high,low).mean()) for name,m in candidates.items()}
        check(abs(costs["guard"]-costs["guard_fill"]-costs["guard_tie"]+costs["event"])<1.e-9,"additivity")
        rows.append(dict(wave=w,seed=s,available=int(cap.sum()),event_seats=int(blocked.sum()),
                     changed_event=int((a&~b&cap).sum()),changed_other=int((a&~b&~cap).sum()),
                     windows_different=int(np.any(a!=b,1).sum()),cost=costs))
    totals={k:sum(r[k] for r in rows) for k in ("available","event_seats","changed_event","changed_other","windows_different")}
    totals.update(total_seats=7680,worlds=30720,total_windows=1920)
    scores={}
    for k in rows[0]["cost"]:
        values=[np.mean([r["cost"]["event"]-r["cost"][k] for r in rows if r["seed"]==s])
                for s in sorted({r["seed"] for r in rows})]
        scores[k]=estimate(values)
    return dict(axis=axis,step=step,totals=totals,benefit_vs_event=scores,rows=rows)


if __name__=="__main__":
    check(os.getenv("CUDA_VISIBLE_DEVICES")=="-1" and os.getenv("CODEX_HOOK")=="0","cpu")
    root=Path(sys.argv[1])
    jobs=[(root,f"c{b:02d}-{k}",u) for b in (1,2) for k in SHARED for u in (128,384)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        data=[row for panel in pool.map(read_panel,jobs) for row in panel]
    result=[compare(data,ax,u) for ax in ("N","L") for u in (128,384)]
    rates=[]
    for b in (1,2):
        for m in ("N_event","N_guard","L_event","L_guard"):
            w=f"c{b:02d}-{m}"
            base=root/"run"/w
            record=load(root/"records"/(w+".json"))
            check(digest(base/"blocks.jsonl")==record["blocks"],"telemetry")
            q=np.asarray([json.loads(line)["stats"] for line in (base/"blocks.jsonl").read_bytes().splitlines()])
            check(q.shape==(512,8,21),"telemetry dimensions")
            for j,s in enumerate(record["seeds"]):
                rates.append(dict(wave=w,seed=s,opportunity=q[:,j,10].reshape(8,64).mean(1).tolist()))
    Path(sys.argv[2]).write_text(json.dumps(dict(source=digest(__file__),results=result,training=rates),
                              sort_keys=True,allow_nan=False)+"\n")
    for a in result:print(a["axis"],a["step"],a["totals"],{m:round(v["mean"],6) for m,v in a["benefit_vs_event"].items()})
