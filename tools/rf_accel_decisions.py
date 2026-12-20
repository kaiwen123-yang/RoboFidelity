"""Disjoint historical samples: test sensitivity to the fixed GPU price table."""
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
import numpy as np
import torch as t
from tools import rf_behavior_fit as old,rf_speed_budget as reg
from tools.rf_world_state import check,load,digest,save


def run(root):
    t.set_num_threads(1)
    data=root/"results"
    m=load(data/"model.json")
    prices=load(data/"price.json")
    check(m["trained"]==list(old.DEV) and not set(m["trained"])&set(old.TEST)
          and prices["raw"]==digest(data/"price-raw.json"),"binding")
    samples=old.collect(root.parent/"behave18")
    out={}
    for seed in old.TEST:
        x=np.concatenate([x.numpy() for s,x,y in samples if s==seed]).astype(float)
        y=np.concatenate([y["L"].numpy() for s,x,y in samples if s==seed]).astype(float)
        check(x.shape==(1920,39),"panel")
        proxy=np.log1p(y[:,:,5:]/m["unit"]).clip(0,8).mean(-1).reshape(-1,16,2)
        delta=proxy[...,0]-proxy[...,1]
        p,g,h=[reg.infer(x,k)[:,0].reshape(-1,16) for k in m["models"]]
        p=p.clip(0,1)
        signed=p*g.clip(0)-(1-p)*h.clip(0)
        speed=x[:,18].reshape(-1,16)
        # Lower median, matching torch.median for even-length arrays.
        fast=speed>np.partition(speed,7,axis=1)[:,7:8]
        cost=np.where(fast,prices["fast"],prices["slow"])
        metrics={}
        for key,score in (("probability",p),("gain",signed),("ratio",signed/cost),
                          ("reversed_price",signed/np.where(fast,prices["slow"],prices["fast"])),
                          ("hindsight",delta)):
            ranks=np.argsort(np.argsort(-score,axis=1,kind="stable"),axis=1,kind="stable")
            selected=ranks<4
            if key=="gain":
                plain=selected
            metrics[key]=dict(proxy=float(proxy[...,0].mean()-(selected*delta).mean()),
                              actual_positive=float((delta[selected]>0).mean()),
                              negative_prediction=int((signed[selected]<0).sum()),
                              replaced_vs_gain=None if key=="probability" else int((selected&~plain).sum()))
        out[str(seed)]=dict(uniform=float(proxy[...,0].mean()-.25*delta.mean()),positions=len(x),
                            selected=len(x)//4,metrics=metrics)
    summary={k:float(np.mean([r["metrics"][k]["proxy"] for r in out.values()])) for k in metrics}
    summary["uniform"]=float(np.mean([r["uniform"] for r in out.values()]))
    check(abs(summary["gain"]-load(data/"held.json")["predicted"])<1e-10,"repeat")
    save(data/"price-ablation.json",dict(source=digest(__file__),model=digest(data/"model.json"),
         price=digest(data/"price.json"),rows=out,mean=summary,
         scope="4 of 16 replay, velocity-based prices from 4096-world microtest. No PPO timing or qualification."))
    print(summary)


if __name__=="__main__":
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1" and os.environ.get("CODEX_HOOK")=="0","CPU")
    run(Path(sys.argv[1]))
