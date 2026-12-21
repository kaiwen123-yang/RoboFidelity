"""Held-out, pre-solve budget replay. Repetitions change units, never sample size."""
from pathlib import Path
import sys
import os
import numpy as np
import torch as t
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_behavior_fit as fit,rf_speed_budget as reg
from tools.rf_world_state import save,check,load,digest
from robofidelity import private21 as policy


def replay(root,frozen):
    source=root.parent/"accel20/results/model.json"
    model=load(source)
    check(model["trained"]==list(fit.DEV) and not set(fit.TEST)&set(fit.DEV),"seeds")
    archive=root.parent/"behave18"
    check(model["extractor"]==digest(fit.__file__) and model["data"]==digest(archive/"calibration.json"),
          "historical input")
    data=[(s,x,y["L"]) for s,x,y in fit.collect(archive) if s in fit.TEST]
    seeds=[s for s,_,_ in data]
    x=np.concatenate([a.numpy() for _,a,_ in data]).astype(float)
    y=np.concatenate([b.numpy() for _,_,b in data]).astype(float)
    loss=np.log1p(y[:,:,5:]/model["unit"]).clip(0,8).mean(-1).reshape(24,20,16,2)
    p,g,h=[reg.infer(x,m)[:,0].reshape(24,20,16) for m in model["models"]]
    p=p.clip(0,1)
    benefit=p*g.clip(0)-(1-p)*h.clip(0)
    scores=t.tensor(benefit,dtype=t.float32).repeat_interleave(32,dim=2)
    check(scores.shape==(24,20,512),"coverage")
    results={}
    for method in policy.POLICIES:
        def choose(batch):
            alg=policy.Allocator(method,frozen,"cpu",t)
            high=t.empty_like(batch,dtype=t.bool)
            metrics=[]
            for j in range(20):
                metrics.append(alg.choose(batch[:,j],j,high[:,j]))
            return high,t.stack(metrics,1)
        mask,stats=choose(scores)
        check(t.equal(mask.flip(0),choose(scores.flip(0))[0]),"swap lanes")
        check(t.equal(mask,t.cat([choose(scores[i:i+1])[0] for i in range(24)])),"solo")
        mask=mask.reshape(24,20,16,32)
        check(t.equal(mask,mask[:,:,:,:1].expand_as(mask)),"duplicate split")
        use=mask[:,:,:,0].numpy()
        check((use.sum((1,2))==80).all(),"private budget")
        proxy=np.where(use,loss[:,:,:,1],loss[:,:,:,0]).mean((1,2))
        by_seed={str(s):float(proxy[np.array(seeds)==s].mean()) for s in fit.TEST}
        results[method]=dict(proxy=float(proxy.mean()),by_seed=by_seed,
                 nonconstant=int((use.sum(2)!=4).sum()),changed=int((stats[:,:,0]!=stats[:,:,1]).sum()),
                 histogram=np.bincount(use.sum(2).ravel()//4,minlength=5).tolist(),
                 worst_loss=float(stats[:,:,2].max()),private=True)
    uniform=float((.75*loss[...,0]+.25*loss[...,1]).mean())
    old=load(root.parent/"accel20/results/held.json")
    check(abs(old["predicted"]-results["L_rank"]["proxy"])<1.e-6,"top-k reproduction")
    return dict(schema="rf.cost.proxy.1",source=digest(__file__),policy=digest(policy.__file__),
                model=digest(source),cost=policy.relative_cost(frozen),seeds=list(fit.TEST),
                n=7680,panels=24,steps=20,worlds=16,methods=results,uniform=uniform,
                scope="20 archived decisions per panel with gaps. Repeated 32 times only to convert units. "
                      "Paired local proxy on historical data, neither training nor fresh E12.")


if __name__=="__main__":
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1" and os.environ.get("CODEX_HOOK")=="0","CPU")
    t.set_num_threads(1)
    root=Path(sys.argv[1])
    files=[root/"results"/(k+".json") for k in ("grid","extension")]
    meter=root/"results/meter.json"
    report=replay(root,policy.verified(map(load,files),load(meter)))
    report.update(grids=[digest(f) for f in files],meter=digest(meter))
    save(root/"results/replay.json",report)
    print(report["methods"],flush=True)
