"""CPU interface exercise. Synthetic risk model, no observations from held-out continuations."""
from contextlib import ExitStack
from pathlib import Path
import os
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_blend_guard as guard,rf_blend_queue as q,rf_blend_branch as branch
from tools.rf_fuse_dry import cpu
from tools.rf_world_state import check,digest,load,save
from robofidelity import order21 as order
import torch as t


def exercise(root):
    t.set_num_threads(1)
    t.manual_seed(10422052)
    reg=q.design(root)
    check(reg==load(root/"plan.json"),"registration")
    w=guard.p
    n=4096
    fields=[t.randn(n,k) for k in (19,18)]+[t.rand(n,11,4),t.zeros(n,dtype=t.long),
            t.zeros(n,dtype=t.int32)]+[t.randn(n,k) for k in (3,48,12,12,12)]
    fields[2][::8,:,0]=32.;fields[2][::8,:,3]=32.;fields[3][::8]=-1
    fields[5][1::8,0]=0.;fields[4][1::8]=96
    x=w.old.behavior.features(*fields)
    model=order.fit([dict(seed=s,x=[float(i+j%3) for j in range(10)],
                  delta=[[i+1,-i-1],[i,-i],[i+1,-i-1],[i,-i]]) for s in order.DEV for i in range(3)])
    model["bias"]=[1.,1.,-1.,-1.]
    model["matrix"]=[[0.,.01,0.,0.] for _ in range(10)]
    args=[t.tensor(model[k],dtype=t.float32) for k in ("mu","sd","bias","matrix")]
    net=t.randn(8,512)
    noise=t.rand(8,512)
    ref,_=guard.choose(x,net,noise,args)
    for j in range(8):
        sl=slice(512*j,512*(j+1))
        z=branch.inputs(x[sl],net[j])
        expected=branch.predict(z,model)
        check(t.allclose(2+expected[:,1],ref[j],rtol=1.e-6,atol=1.e-6),"private ranks")
    raw=load(root.parent/"behave18/models/local.json")
    data={}
    with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
        for f in ("ones","empty","zeros","Generator","rand","tensor","arange"):
            stack.enter_context(patch.object(t,f,cpu(getattr(t,f))))
        stack.enter_context(patch.dict(w.policy.POLICIES,{k:(1,0.,0.) for k in w.specs.BURSTS}))
        def loader(path):
            return model if path.name=="order-model.json" else load(path)
        stack.enter_context(patch.object(guard,"load",loader))
        stack.enter_context(patch.object(guard,"digest",
            lambda path:"dummy" if path.name=="order-model.json" else digest(path)))
        def emulate(root,key,spec):
            path=Path(tmp)/key
            path.mkdir()
            args=SimpleNamespace(out=path,seeds=spec["seeds"],cohort=22,arm=spec["arm"],
                                 price_root=root.parent/"accel20/results")
            with q.old.configure(w.old,spec):
                custom="executor" in spec
                if custom:
                    frozen,routes=w.budget.routes_for(root.parent/"cost21",spec)
                    impl=w.scheduler(frozen,spec)
                else:impl=w.old.Lean
                learner=impl(args,raw)
                sim=SimpleNamespace(hist={},route_log=[],cache={},reads=0)
                for j in range(32):
                    learner.queue=[tuple(v[i:i+512] for v in fields) for i in range(0,n,512)]
                    mask=learner.choose()
                    check(mask.dtype==t.bool and mask.shape==(n,),"mask")
                    if custom:
                        k=int(mask.sum())
                        sim.route_log.append(k)
                        pair=k,routes[k]
                        sim.hist[pair]=sim.hist.get(pair,0)+1
                        if not spec["reuse"] or (j+1)%learner.cost.window:sim.reads+=1
                        learner.record(sim)
                learner.adv={k:t.tensor(1.) for k in args.seeds}
                r=learner.finish(1)
                learner.file.close()
                check(r["physical_steps"]=={"high":1638400,"coarse":819200}.get(spec["arm"],1024000),
                      "physics clock")
                data[key]=dict(masks=digest(path/"masks.bin"),reads=sim.reads,steps=r["physical_steps"])
        stack.enter_context(patch.object(guard.worker,"train",emulate))
        for k,spec in q.plan.screen().items():guard.run(root,k,spec)
        for k,r in data.items():
            if "_" in k:check(r["masks"]==data[k.split("_")[0]]["masks"],"match "+k)
    save(root/"results/dry.json",dict(source=digest(__file__),rows=data,plan=digest(root/"plan.json"),
        scope="Only CPU masks with dummy model. No control rewards or timing."))
    print("passed",len(data),flush=True)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    exercise(Path(sys.argv[1]))
