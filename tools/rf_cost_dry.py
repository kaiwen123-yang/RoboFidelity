"""Exercise all 64 mask configurations and historical qualification accounting, CPU only."""
from contextlib import ExitStack
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_cost_queue as queue,rf_cost_train as worker,rf_behavior_eval as score
from tools.rf_fuse_dry import cpu
from tools.rf_world_state import check,digest,save,load
from robofidelity import cost_plan as plan,private21
import torch as t


def run(root):
    t.set_num_threads(1)
    t.manual_seed(981627)
    cfg=queue.design(root)
    check(cfg==load(root/"plan.json"),"live plan")
    n=4096
    fields=[t.randn(n,k) for k in (19,18)]+[t.rand(n,11,4),t.zeros(n,dtype=t.long),
            t.zeros(n,dtype=t.int32)]+[t.randn(n,k) for k in (3,48,12,12,12)]
    data=load(root.parent/"behave18/models/local.json")
    rows={}
    with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
        for name in ("ones","empty","zeros","Generator","rand","tensor","arange"):
            stack.enter_context(patch.object(t,name,cpu(getattr(t,name))))
        for key,spec in plan.screen().items():
            out=Path(tmp)/key
            out.mkdir()
            arm=spec["arm"]
            args=SimpleNamespace(out=out,seeds=spec["seeds"],cohort=22,arm=arm,
                                 price_root=root.parent/"accel20/results")
            with queue.old.configure(worker.old,spec):
                active=arm in private21.POLICIES
                if active:
                    frozen,routes=worker.routes_for(root,spec)
                    cls=worker.allocator(frozen)
                else:cls=worker.old.Lean
                s=cls(args,data)
                hist={}
                for j in range(32):
                    s.queue=[tuple(v[a:a+512] for v in fields) for a in range(0,n,512)]
                    mask=s.choose()
                    check(mask.dtype==t.bool and mask.shape==(n,),"decision")
                    if active:
                        k=int(mask.sum())
                        pair=(k,routes[k])
                        hist[pair]=hist.get(pair,0)+1
                        s.record(SimpleNamespace(hist=hist))
                s.adv={k:t.tensor(1.) for k in args.seeds}
                rec=s.finish(1)
                s.file.close()
                steps={"high":1638400,"coarse":819200}.get(arm,1024000)
                check(rec["physical_steps"]==steps and rec["mask"]==digest(out/"masks.bin"),"clock")
                rows[key]=dict(mask=rec["mask"],mode=s.mode,steps=steps)
    for k,v in rows.items():
        stage,name=k.split("-",1)
        ref=plan.twin(name)
        if ref:check(rows[stage+"-"+ref]==v,"identity "+k)
    old=root.parent/"joint20"
    record=load(old/"records/f1-fine.json")
    start=load(old/"logs/f1-fine-train.json")["started"]
    reports={}
    times={}
    for u in plan.POINTS:
        reports[u]=score.summarize(load(old/"scores"/f"f1-fine-{u}.json"),record,u)
        times[u]=load(old/"logs"/f"f1-fine-{u}.json")["finished"]-start
    result=plan.quality(reports,times)
    check(result["confirmed"]==load(old/"done/f1-fine.json")["sustained"],"old E12 confirmation")
    added=queue.quality(dict(best=result,fine=result),120.)["fine"]
    check(added["warm"]["matched_saving_pct"]==0 and added["cold"]["matched_saving_pct"]<0,
          "calibration charge")
    save(root/"results/dry.json",dict(source=digest(__file__),queue=digest(queue.__file__),
         registration=digest(root/"plan.json"),rows=rows,reference=result,calibration_test=added,
         scope="Synthetic CPU inputs for one update, all arms. Historical held-fixed evaluation. No GPU timing."))
    print("checked",len(rows),result["confirmed"],flush=True)


if __name__=="__main__":
    check(os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU only")
    run(Path(sys.argv[1]))
