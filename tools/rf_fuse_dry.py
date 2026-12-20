"""Exercise all scheduled masks and score accounting using CPU data, outside a trainer."""
from pathlib import Path
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch
import json
import os
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_fuse_queue as q,rf_fuse_train as worker,rf_behavior_eval as score
from tools.rf_world_state import check,load,save,digest
import torch as t
import numpy as np


def cpu(op):
    def call(*args,**kw):
        if kw.get("device")=="cuda":kw["device"]="cpu"
        return op(*args,**kw)
    return call


def run(root):
    t.set_num_threads(1)
    old=root.parent/"behave18"
    prices=root.parent/"accel20/results"
    t.manual_seed(61222)
    n=1024
    fields=[t.randn(n,k) for k in (19,18)]+[t.rand(n,11,4),t.zeros(n,dtype=t.long),
            t.zeros(n,dtype=t.int32)]+[t.randn(n,k) for k in (3,48,12,12,12)]
    check(worker.behavior is worker.base.rules,"alias")
    errors={}
    rows={}
    with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
        for name in ("ones","empty","zeros","Generator","rand","tensor"):
            stack.enter_context(patch.object(t,name,cpu(getattr(t,name))))
        for name,spec in list(q.plan.cases()[1].items())[:len(q.plan.SCREEN)]:
            out=Path(tmp)/name
            out.mkdir()
            args=SimpleNamespace(out=out,seeds=[983101,983102],cohort=22,arm=spec["arm"],price_root=prices)
            with q.configure(worker,spec):
                schedule=worker.prev.scheduler(root.parent/"accel20") if spec["legacy"] else worker.Lean
                s=schedule(args,load(old/"models/local.json"))
                for j in range(32):
                    s.queue=[tuple(v[a:a+512] for v in fields) for a in (0,512)]
                    sel=s.choose()
                    check(sel.shape==(n,) and sel.dtype==t.bool,"choice")
                    if spec["legacy"]:
                        s.record(SimpleNamespace(q=fields[0],v=fields[1]))
                s.adv={k:t.tensor(1.) for k in args.seeds}
                r=s.finish(1)
                s.file.close()
                rows[name]=dict(mode=s.mode,mask=r["mask"],steps=r["physical_steps"])
    for key in ("shared","pack","two","dual","move","rotate","both","dualmv","dualjt","sharedjt"):
        if key!="move":
            check(rows["s1-"+key]["mask"]==rows["s1-legacy"]["mask"],"mask drift")
    check(rows["s1-period"]["steps"]==1024000 and rows["s1-period"]["mode"]=="H","period")
    j=root.parent/"joint20"
    d=load(j/"done/f1-fine.json")
    rec=load(j/"records/f1-fine.json")
    scores={}
    times={}
    start=load(j/"logs/f1-fine-train.json")["started"]
    for u in q.plan.POINTS:
        scores[u]=score.summarize(load(j/"scores"/f"f1-fine-{u}.json"),rec,u)
        times[u]=load(j/"logs"/f"f1-fine-{u}.json")["finished"]-start
    result=q.plan.quality(scores,times)
    check(result["confirmed"]==d["sustained"] and result["final_hits"]==d["final_hits"],"confirmation drift")
    save(root/"results/dry.json",dict(source=digest(__file__),queue=digest(q.__file__),rows=rows,
         historical= result,scope="CPU mask branches and historical E12 accounting; no new policy metrics"))
    print("OK",len(rows),result["confirmed"])


if __name__=="__main__":
    check(os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    run(Path(sys.argv[1]))
