"""Read a completed prefix from a running wave on CPU, without copying future records."""
from collections import Counter
import argparse
import hashlib
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_behavior_audit as audit
from tools.rf_behavior_campaign import pins
from tools.rf_behavior_eval import policies
from tools.rf_world_state import check,digest,load,save


def snapshot(root,wave,u):
    import torch as t
    t.set_num_threads(1)
    plan=load(root/"design.json")
    pins(root,plan)
    spec=plan["waves"][wave]
    d=root/"run"/wave
    meta=load(d/"run.json")
    check(u in audit.POINTS and u<=load(d/"live.json")["update"],"incomplete prefix")
    check(meta["updates"]==512 and meta["seeds"]==spec["seeds"] and meta["worlds"]==4096
          and meta["method"]==spec["arm"] and meta["cohort"]==spec["cohort"],"wave identity")
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        with (d/"masks.bin").open("rb") as f:(p/"masks.bin").write_bytes(f.read(u*32*8*64))
        with (d/"blocks.jsonl").open("rb") as f:(p/"blocks.jsonl").write_bytes(b"".join(next(f) for _ in range(u)))
        rows=audit.verify_mask(p,dict(meta,updates=u))
        masks=digest(p/"masks.bin")
        blocks=digest(p/"blocks.jsonl")
    totals=Counter()
    learners={}
    predictions={}
    for k in audit.LANDMARKS:
        if k>u:break
        path=d/f"forecast-{k}.json"
        f=load(path)
        check(f["run"]==digest(d/"run.json") and f["model"]==plan["forecast"] and
              f["step"]==k<=f["at_update"]<512 and
              all(f["rows"][str(s)]["checkpoint"]==rows[k-1]["checkpoint"][str(s)] for s in meta["seeds"]),
              "prospective prediction")
        predictions[str(k)]=digest(path)
    for s in map(str,meta["seeds"]):
        base=d/s
        logs=audit.read_rows(base/"progress.jsonl",u)
        counter=Counter()
        for j,(x,y) in enumerate(zip(logs,rows,strict=True),1):
            check((x["update"],x["optimizer_steps"],x["feedback_steps"],x["policy_decisions"],x["physics_steps"])
                  ==(j,32*j,163840*j,16384*j,audit.substeps(meta["method"],j))
                  and y["physical_steps"]==x["physics_steps"],"clock")
            counter.update(x["counts"])
            check(x["counts"]==y["counts"][s] and x["totals"]==dict(counter)
                  and all(math.isfinite(x[k]) for k in audit.FIELDS),"non-finite or missing record")
        totals.update(counter)
        cp=audit.checkpoint(base,u)
        start=load(base/"start.json")
        check(cp["protocol"]==start["protocol"] and cp["protocol"]["training_worlds"]==512 and
              cp["schedule_sha256"]==start["schedule_sha256"],"schedule")
        opt=cp["optimizer"]["state"]
        check(len(opt)==17 and all(int(x["step"])==32*u for x in opt.values()),"Adam")
        actor=hashlib.sha256()
        for name,tensor in sorted(cp["actor"].items()):
            actor.update(name.encode())
            actor.update(tensor.contiguous().numpy().tobytes())
        ck=logs[-1]["checkpoint"]["sha256"]
        check(ck==rows[-1]["checkpoint"][s],"checkpoint receipt")
        learners[s]=dict(init=audit.ident(base),counts=dict(counter),
                         checkpoints={str(u):dict(checkpoint=ck,actor=actor.hexdigest())})
    record=dict(method=meta["method"],seeds=meta["seeds"],learners=learners)
    check(len(policies(d,record,u))==8,"independent evaluation loader")
    check(len({r["checkpoints"][str(u)]["actor"] for r in learners.values()})==8,"aliased actor")
    per_update=statistics.median(y["from_loop_s"]-x["from_loop_s"] for x,y in zip(rows,rows[1:]))
    return dict(schema="rf.behavior.prefix.v1",wave=wave,source=digest(__file__),design=digest(root/"design.json"),
        run=digest(d/"run.json"),through=u,worlds=meta["worlds"],adam_each=u*32,actions=u*32*4096,
        physical_steps=8*audit.substeps(meta["method"],u),counts=dict(totals),masks=masks,blocks=blocks,
        process_s=rows[-1]["from_process_s"],median_update_s=per_update,forecasts=predictions,**record)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("wave")
    parser.add_argument("step",type=int)
    parser.add_argument("--recheck",action="store_true")
    a=parser.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    result=snapshot(a.root,a.wave,a.step)
    path=a.root/"checks"/f"{a.wave}-{a.step}.json"
    if a.recheck:
        original=load(path)
        check(dict(result,source=original["source"])==original,"changed scientific data")
        result["original"]=digest(path)
        path=path.with_suffix(".rechecked.json")
    if not path.exists():save(path,result)
    check(load(path)==result,"changed prefix")
    print({k:v for k,v in result.items() if k not in ("learners","source","design","run","masks","blocks")})
