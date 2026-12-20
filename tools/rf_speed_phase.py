"""Enumerate temporal phase aliases on the same 20 held-out probes, no new GPU work."""
from pathlib import Path
import json
import os
import sys
import numpy as np
import rf_speed_budget as budget


def analyze(root,u):
    table=budget.panel(root.parent/"behave18","c02",u,{})["L"]
    cfg=budget.read(root/"budget/heads.json")["heads"]["L"+str(u)]
    target=budget.decide(table["x"],cfg).reshape(13,8,20,16)
    event=table["tiers"].reshape(target.shape)>0
    cost=table["cost"].mean(-1).reshape(13,8,20,16,2)
    low=cost[...,0]
    high=cost[...,1]
    rates=(target|event).sum(-1).clip(1,15)/16.
    j=np.array(budget.INDICES)%32
    seq=np.arange(32)[:,None,None,None]
    shift=np.array(budget.SEEDS["c02"])[None,None,:,None]
    choices={}
    for k,offset in [("common",0),("offset",shift)]:
        tau=((13*j+seq+offset)%32+.5)/32
        choices[k]=rates[None,:,:,:]>=tau
    raw=target.sum(-1)/16.
    choices["raw"]=raw[None,:,:,:]>=((13*j+seq)%32+.5)/32
    check=budget.check
    check(np.all(choices["common"].mean(0)==rates) and
          np.all(choices["offset"].mean(0)==rates),"phase probabilities")
    stats={}
    for name,selected in choices.items():
        splits=selected.any(2)&~selected.all(2)
        loss=np.where(selected[:,:,:,:,None],high,low).mean((1,2,3,4))
        share=selected.mean((1,2,3))
        stats[name]=dict(phase_fine=share.tolist(),phase_loss=loss.tolist(),avg_fine=float(share.mean()),
            mean_loss=float(loss.mean()),split_by_phase=splits.sum((1,2)).tolist(),
            group_runs=int(splits.size+splits.sum()),group_cases=int(splits.size),
            split_fraction=float(splits.mean()),event_capture=float((selected[...,None]&event).sum()/(32*event.sum())))
    check(abs(stats["common"]["mean_loss"]-stats["offset"]["mean_loss"])<1.e-12,"marginal cost")
    return dict(update=u,arms=13,seeds=8,indices=budget.INDICES,worlds=16,shifts=32,
        uniform25=float((.75*low+.25*high).mean()),whole_dynamic=float(np.where(target,high,low).mean()),
        per_world_same_rate=float((high*rates[...,None]+low*(1-rates[...,None])).mean()),
        stats=stats)


if __name__=="__main__":
    budget.check(os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","offline")
    root=Path(sys.argv[1])
    rows=[analyze(root,u) for u in (128,384)]
    out=dict(code=budget.sha(Path(__file__)),heads=budget.sha(root/"budget/heads.json"),rows=rows)
    budget.write(root/"results/phase.json",out)
    for row in rows:
        print(row["update"],row["uniform25"],row["whole_dynamic"])
        for k,v in row["stats"].items():
            print(k,v["avg_fine"],v["split_fraction"],v["mean_loss"],v["event_capture"])
