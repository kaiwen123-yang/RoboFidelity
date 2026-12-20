"""Fit a signed, local learning-error proxy on frozen Go2 counterfactual labels.

Use the separate GPU measurement to price requests. This is not a claim about
long-term control. The train/validation populations were used in earlier work.
"""
from pathlib import Path
from statistics import median
import os
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_world_state import check,save,load,digest


def prices(records):
    # Average incremental price per high world in a batch, not a per-thread timer.
    def delta(k):
        return [(r[k]-r["low"])/1024 for r in records]
    typical=median(delta("fast")+delta("slow"))
    check(typical>0,"nonpositive price: do not promote")
    low,high=median(delta("slow")),median(delta("fast"))
    # Two complete rotations must agree on ordering, or use the common batch price.
    gaps=[r["fast"]-r["slow"] for r in records]
    consistent=(min(low,high)>0 and median(gaps[:6])*median(gaps[6:])>0
                and max(sum(d>0 for d in gaps),sum(d<0 for d in gaps))>=10)
    return dict(stratified=consistent,slow=low if consistent else typical,fast=high if consistent else typical,
                raw_slow=low,raw_fast=high,common=typical,scope="ms/high world, marginal batch average")


def price(root):
    from tools.rf_speed_trace import t,wp,init,bank,cold,fit,gpu
    from tools import rf_accel_world as mod
    base,cfg=init()
    n=4096
    record=[]
    with fit.physics(gpu,base,"fixed"),t.no_grad():
        shared=mod.SharedStep(n,cfg,"split")
        low=mod.BASE(n,cfg,"L")
        for b in range(12):
            x=bank(n,983201+b,2)
            speed=x[1][:,6:].norm(dim=1).view(8,512)
            order=speed.argsort(dim=1,stable=True)
            labels=["slow","low","fast"]
            i=(b//2)%3
            labels=labels[i:]+labels[:i]
            if b%2:labels.reverse()
            row={"order":labels}
            for label in labels:
                p=low if label=="low" else shared
                cold(p,x)
                wp.synchronize()
                begin=time.perf_counter()
                take=order[:,-128:] if label=="fast" else order[:,:128]
                choice=t.zeros_like(speed,dtype=t.bool).scatter_(1,take,True).flatten()
                out=p.execute(x[2][0],x[3],x[4],choice)
                wp.synchronize()
                row[label]=1000*(time.perf_counter()-begin)
                check(not out[3].any().item(),"invalid")
                row[label+"_warnings"]=int((out[4]!=0).sum())
            record.append(row)
            print("price",b,row,flush=True)
    d=dict(rows=record,source=digest(__file__),world=digest(mod.__file__),
           scope="paired action samples; velocity strata, fixed ordering cost in both arms, shared card")
    save(root/"results/price-raw.json",d)
    save(root/"results/price.json",dict(**prices(record),raw=digest(root/"results/price-raw.json")))


def model(root):
    import numpy as np
    import torch
    from tools import rf_behavior_fit as f,rf_speed_budget as reg
    torch.set_num_threads(1)
    source=root.parent/"behave18"
    samples=f.collect(source)
    def fold(seeds):
        x=np.concatenate([x.numpy() for s,x,y in samples if s in seeds]).astype(float)
        y=np.concatenate([y["L"].numpy() for s,x,y in samples if s in seeds]).astype(float)
        return x,y
    x,y=fold(f.DEV)
    unit=y[:,:,5:].mean((0,1)).clip(1e-5)
    def loss(y):
        return np.log1p(y[:,:,5:]/unit).clip(0,8).mean(-1)
    change=loss(y)[:,0]-loss(y)[:,1]
    mask=change>0
    models=[reg.regress(x,mask[:,None].astype(float),reg.WHOLE),
            reg.regress(x[mask],change[mask,None],reg.WHOLE),
            reg.regress(x[~mask],-change[~mask,None],reg.WHOLE)]
    output=dict(models=models,unit=unit.tolist(),trained=list(f.DEV),source=digest(__file__),
                proxy="log magnitudes of TD/value/advantage/clip/action changes, low minus high",
                data=digest(source/"calibration.json"),extractor=digest(f.__file__),
                features=digest(f.rule.__file__),regression=digest(reg.__file__))
    save(root/"results/model.json",output)
    xv,yv=fold(f.TEST)
    p,g,h=[reg.infer(xv,m)[:,0] for m in models]
    p=p.clip(0,1)
    score=p*g.clip(0)-(1-p)*h.clip(0)
    costs=loss(yv).reshape(-1,16,2)
    gain=costs[...,0]-costs[...,1]
    def evaluate(values):
        rank=np.argsort(-values.reshape(-1,16),axis=1,kind="stable")[:,:4]
        return float(costs[...,0].mean()-np.take_along_axis(gain,rank,axis=1).mean()/4)
    report=dict(model=digest(root/"results/model.json"),n=len(xv),seeds=list(f.TEST),
                uniform=float((.75*costs[...,0]+.25*costs[...,1]).mean()),predicted=evaluate(score),
                best_after=evaluate(gain),worst_after=evaluate(-gain),
                brier=float(np.mean((p-(gain.ravel()>0))**2)),
                constant_brier=float(np.mean((mask.mean()-(gain.ravel()>0))**2)),
                probability_only=evaluate(p),low=float(costs[...,0].mean()),high=float(costs[...,1].mean()),
                scope="16-world held-out historical samples, local proxy only, uniform prices")
    save(root/"results/held.json",report)
    print("held",report,flush=True)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0","environment")
    folder=Path(sys.argv[1])
    if sys.argv[2]=="model":
        check(os.environ["CUDA_VISIBLE_DEVICES"]=="-1","CPU")
        model(folder)
    elif sys.argv[2]=="price":
        price(folder)
    else:
        raise ValueError("unknown step")
