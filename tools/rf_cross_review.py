"""Reduce CPU PPO records and bind the held-out scores to their independent training seeds."""
import hashlib
import json
from pathlib import Path
import sys
from statistics import mean
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.rf_pool import sha,read,write,check


def verify(root):
    manifest=root/"cpu.json"
    cfg=read(manifest)
    proof=read(root/"lanes-complete.json")
    check(proof["plan"]==sha(manifest) and set(proof["states"])==set(cfg["experiments"]) and
          all(v=="done" for v in proof["states"].values()),"incomplete CPU cohort")
    check(all(sha(ROOT/f)==h for f,h in cfg["pins"].items()),"training program drift")
    group={}
    starts={}
    receipts={}
    for key,spec in sorted(cfg["experiments"].items()):
        f=root/"results"/(key+".json")
        x=read(f)
        b=root/"run"/key
        check(x["plan"]==sha(manifest) and x["progress"]==sha(b/"progress.jsonl") and
              x["finished"] and (x["seed"],x["robot"],x["ms"])==(spec["seed"],spec["robot"],spec["ms"]),"identity")
        token=x["robot"],x["seed"]
        check(starts.setdefault(token,x["initial"])==x["initial"],"paired initialization")
        log=[json.loads(v)for v in (b/"progress.jsonl").read_bytes().splitlines()]
        check([v["update"]for v in log]==list(range(1,129)) and x["decisions"]==16*128*32,"clock")
        check(x["substeps"]==x["decisions"]*(20//x["ms"]),"integration clock")
        for step in (32,64,128):
            check(x["checkpoints"][str(step)]["sha256"]==sha(b/f"u{step}.pt"),"checkpoint")
        for row in (x["initial_eval"],x["zero"],*x["scores"].values()):
            check(row["success"]==sum(t>=10 for t in row["hold"]) and row["scenario"]==cfg["assessment"]["seed"]
                  and row["trials"]==24 and row["step_ms"]==1,"control")
        receipts[key]=sha(f)
        group.setdefault(x["robot"]+"-"+str(x["ms"]),[]).append(x)
    data={}
    for k,r in group.items():
        check(all(x["zero"]==r[0]["zero"] for x in r),"changing controls")
        data[k]=dict(seeds=[x["seed"] for x in r],zero_success=r[0]["zero"]["success"],zero_trials=24,
                     per_checkpoint={u:[x["scores"][str(u)]["success"] for x in r]for u in (32,64,128)},
                     final=sum(x["scores"]["128"]["success"] for x in r),denominator=24*len(r),
                     unsafe=sum(x["scores"]["128"]["unsafe"]for x in r),
                     mean_wall_s=mean(x["wall_s"]for x in r),mean_eval_s=mean(x["eval_s"]for x in r))
    return dict(plan=sha(manifest),pins=cfg["pins"],assessment=cfg["assessment"],receipts=receipts,arms=data,
                scope="Separate CPU pilots. Identical scenario panel repeated within seeds. No GPU or qualification inference.")


if __name__=="__main__":
    r=Path(sys.argv[1])
    for name in ("cross22","cross22b"):
        result=verify(r/name)
        path=r/name/"aggregate.json"
        if path.exists():check(read(path)==json.loads(json.dumps(result)),"changed")
        else:write(path,result)
        for k,v in result["arms"].items():print(name,k,v["zero_success"],v["final"],v["denominator"],v["unsafe"],round(v["mean_wall_s"],2))
