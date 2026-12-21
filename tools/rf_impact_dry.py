"""CPU-only interface tests of registered Go2 choices. No GPU timings."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import os
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_impact_queue as q,rf_impact_train as worker
from tools.rf_fuse_dry import cpu
from tools.rf_world_state import check,load,digest,save
from robofidelity import private21,impact_specs
import torch as t


def study(root):
    t.set_num_threads(1)
    t.manual_seed(2091774)
    cfg=q.design(root)
    check(cfg==load(root/"plan.json"),"registration")
    params=load(root.parent/"behave18/models/local.json")
    n=4096
    fields=[t.randn(n,k) for k in (19,18)]+[t.rand(n,11,4),t.zeros(n,dtype=t.long),
            t.zeros(n,dtype=t.int32)]+[t.randn(n,k) for k in (3,48,12,12,12)]
    # Zero history sign, forces below 1 N and no stop make event priority
    # identically random. Keep this null input as a separate negative control.
    features=worker.old.behavior.features(*fields)
    check(not features[:,:2].any(),"null event control")
    fields[2][::8,:,0]=32.
    fields[2][::8,:,3]=32.
    fields[3][::8]=-1
    fields[5][1::8,0]=0.
    fields[4][1::8]=96
    features=worker.old.behavior.features(*fields)
    check(features[:,0].sum()==512 and features[:,1].sum()==512,"event fixture")
    stats={}
    with tempfile.TemporaryDirectory() as tmp,ExitStack() as ctx:
        for f in ("ones","empty","zeros","Generator","rand","tensor","arange"):
            ctx.enter_context(patch.object(t,f,cpu(getattr(t,f))))
        ctx.enter_context(patch.dict(private21.POLICIES,{k:(1,0.,0.) for k in impact_specs.BURSTS}))
        for key,spec in q.plan.screen().items():
            arm=spec["arm"]
            path=Path(tmp)/"run"/key
            path.mkdir(parents=True)
            options=SimpleNamespace(out=path,seeds=spec["seeds"],cohort=22,arm=arm,
                                    price_root=root.parent/"accel20/results")
            custom="executor" in spec
            with q.old.configure(worker.old,spec):
                if custom:
                    table,routes=worker.budget.routes_for(root.parent/"cost21",spec)
                    cls=worker.scheduler(table,spec)
                else:cls=worker.old.Lean
                s=cls(options,params)
                sim=SimpleNamespace(hist={},route_log=[],cache={},reads=0)
                rounds=5 if arm in impact_specs.BURSTS else 1
                for u in range(1,rounds+1):
                    for j in range(32):
                        s.queue=[tuple(v[i:i+512] for v in fields) for i in range(0,n,512)]
                        mask=s.choose()
                        check(mask.dtype==t.bool and mask.shape==(n,),"shape")
                        if custom:
                            k=int(mask.sum())
                            sim.route_log.append(k)
                            pair=(k,routes[k])
                            sim.hist[pair]=sim.hist.get(pair,0)+1
                            if not spec["reuse"] or (j+1)%s.cost.window:sim.reads+=1
                            s.record(sim)
                    s.adv={k:t.tensor(1.) for k in options.seeds}
                    result=s.finish(u)
                    check(result["physical_steps"]==u*{"high":1638400,"coarse":819200}.get(arm,1024000),"clock")
                s.file.close()
                stats[key]=dict(masks=digest(path/"masks.bin"),mode=s.mode,steps=result["physical_steps"],
                                spec=dict(spec,updates=rounds),reads=sim.reads)
        for name,row in stats.items():
            if "_" in name:
                ref=stats[name.split("_")[0]]
                check(ref["masks"]==row["masks"] and ref["steps"]==row["steps"],"same-selector pair")
        pulses={p:q.pulses(Path(tmp),p,{k:stats[p+"-"+k] for k in ("draw","evt4","net4")}) for p in ("s1","s2")}
    save(root/"results/dry.json",dict(source=digest(__file__),registration=digest(root/"plan.json"),
         pulses=pulses,rows=stats,null_events=0,swap=512,hold=512,
         scope="Synthetic decisions, one update or five for pulse tests. No training."))
    print("CPU mask checks",len(stats),pulses)


if __name__=="__main__":
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES")=="-1" and os.getenv("CODEX_HOOK")=="0","CPU")
    study(Path(sys.argv[1]))
