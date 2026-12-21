"""Read-only derivation of GPU and parent-320 receipts. No training or simulation."""
import hashlib
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_impact_queue as q,rf_impact_cpu as cpu,rf_impact_effects as effects
from tools.rf_world_state import load,check,digest,save
from robofidelity import impact21 as fork


def pilots(root):
    cfg=load(root/"plan.json")
    q.guard(root,cfg)
    audit=load(root/"results/pilot-audit.json")
    data={}
    for k,spec in cfg["pilot"].items():
        path=root/"run"/k
        rec=root/"records"/(k+".json")
        r=load(rec)
        end=load(path/"complete.json")
        check(load(root/"logs"/(k+".json"))["record"]==digest(rec) and spec==r["spec"],"process")
        check(digest(path/"blocks.jsonl")==end["blocks"] and digest(path/"masks.bin")==r["masks"],"rollout")
        blocks=[json.loads(v) for v in (path/"blocks.jsonl").read_bytes().splitlines()]
        counts=blocks[-1]["route_counts"]
        check(sum(counts.values())==64 and r["steps_all"]==16384000,"clock")
        data[k]=dict(process_s=audit["times"][k],loop_s=r["loop_s"],masks=r["masks"],
                     reads=blocks[-1]["host_width_reads"],cache=blocks[-1]["captured_pairs"],
                     falls=r["falls"],warnings=r["warnings"],solver=r["solver"],steps=r["steps_all"],
                     costs_changed=sum(x["changed_from_gain"] for x in blocks),routes=counts,record=digest(rec))
    controls={}
    for k in ("deep","relay"):
        p=root/"results"/("control-"+k+".json")
        v=load(p)
        check(v["exact"] and v["raw"]["rows"]==load(root.parent/"joint20/scores/f1-fine-512.json")["rows"],
              "signals")
        hashes=[hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()
                for x in v["raw"]["rows"]]
        controls[k]=dict(sha=digest(p),rows=hashes,signals=v["signal_hashes"],worlds=v["raw"]["worlds"],
                         passed=v["reference_pass"],falls=v["reference_falls"],reference=v["reference"])
    return dict(schema="rf.impact.gates.1",source=digest(__file__),plan=digest(root/"plan.json"),
                gates=load(root/"results/gates.json"),pilots=data,proofs=audit["proofs"],controls=controls)


def parent320(root):
    cfg=load(root/"cpu-plan.json")
    out=[]
    for g in fork.groups()[:8]:
        key=fork.key(*g)
        p=root/"cpu"/(key+".json")
        rec=cpu.group(root,g,cfg)
        check(load(p)==rec,"cohort")
        out.append(dict(key=key,sha=digest(p),choices=rec["chosen"],
            arms={k:[v["passed"][-1],v["falls"][-1],v["limits"][-1],v["steps"]]
                  for k,v in rec["arms"].items()}))
    pairs=[]
    for a,b in zip(out[:4],out[4:],strict=True):
        check(a["choices"]==b["choices"],"randomization")
        def diff(r,k):
            return [r["arms"][k][i]-r["arms"]["minus"][i] for i in range(2)]
        pairs.append({k:[diff(a,k),diff(b,k)] for k in effects.SINGLE})
    return dict(source=digest(__file__),plan=digest(root/"cpu-plan.json"),groups=out,pairs=pairs,
                summary=load(root/"results/branches-08.json"),
                scope="First parent age 320 only. Same 4 seeds in both orders. No population or GPU claims.")


if __name__=="__main__":
    check(os.getenv("CUDA_VISIBLE_DEVICES")=="-1" and os.getenv("CODEX_HOOK")=="0","CPU")
    root=Path(sys.argv[1])
    name=sys.argv[2]
    save(root/"results"/(name+".json"),{"verification":pilots,"parent320":parent320}[name](root))
