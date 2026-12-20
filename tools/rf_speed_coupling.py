"""Exact shared-threshold and independent-clock split probabilities for fixed Go2 demands."""
from pathlib import Path
import sys
import os
import numpy as np
import rf_speed_budget as budget


def bounds(rate):
    if rate.ndim!=2 or np.any((rate<0)|(rate>1)):raise ValueError("probabilities")
    lower=rate.max(1)-rate.min(1)
    independent=1-rate.prod(1)-(1-rate).prod(1)
    budget.check(np.all(independent>=lower-1e-12),"bound")
    return lower,independent


def run(root):
    prev=budget.read(root/"results/phase.json")
    results=[]
    for prior in prev["rows"]:
        u=prior["update"]
        a=budget.panel(root.parent/"behave18","c02",u,{})["L"]
        head=budget.read(root/"budget/heads.json")["heads"]["L"+str(u)]
        mask=budget.decide(a["x"],head)|(a["tiers"]>0)
        k=mask.reshape(13,8,20,16).sum(3).clip(1,15)
        demand=k.transpose(0,2,1).reshape(-1,8)/16
        lower,independent=bounds(demand)
        thresholds=(np.arange(32)+.5)/32
        gate=demand[:,:,None]>=thresholds
        check=budget.check
        check(np.array_equal(gate.mean(2),demand),"wrong marginal")
        split=gate.any(1)&~gate.all(1)
        check(np.array_equal(split.mean(1),lower) and len(lower)==260,"per-tick bound")
        check(split.sum()+split.size==prior["stats"]["common"]["group_runs"],"phase audit")
        # Alter, remove and reorder all neighbors while preserving one target's schedule.
        consistency=0
        for j in range(8):
            neighbors=np.column_stack([demand[:,j],1-demand[:,(j+1)%8],demand[::-1,(j+5)%8]])
            consistency+=int(((neighbors[:,:,None]>=thresholds)[:,0]!=gate[:,j]).sum())
        check(consistency==0,"private schedule drift")
        results.append(dict(update=u,counts=k.tolist(),pmin=lower.tolist(),p_independent=independent.tolist(),
                    observed=split.sum(1).tolist(),ticks=len(lower),private_mismatch=consistency,
                    mean_lower=float(lower.mean()),mean_independent=float(independent.mean())))
    return dict(code=budget.sha(Path(__file__)),phase=budget.sha(root/"results/phase.json"),results=results)


if __name__=="__main__":
    budget.check(os.getenv("CODEX_HOOK")=="0" and os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","CPU only")
    root=Path(sys.argv[1])
    x=run(root)
    budget.write(root/"results/coupling.json",x)
    for r in x["results"]:print(r["update"],r["ticks"],r["mean_lower"],r["mean_independent"],r["private_mismatch"])
