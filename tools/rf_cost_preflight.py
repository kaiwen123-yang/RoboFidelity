"""Cost21 preflight. Compare identical runs and four learners moved to new peers."""
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from robofidelity import cost_plan as plan,private21
from tools import rf_fuse_queue as prior
from tools.rf_world_state import check,digest,load,save


def compare_peers(root):
    import torch
    import numpy as np
    from tools import rf_behavior_audit as audit
    torch.set_num_threads(1)
    names=["pilot-auto","pilot-peers"]
    jobs=[load(root/"records"/(n+".json")) for n in names]
    folders=[root/"run"/n for n in names]
    ids=sorted(set(jobs[0]["seeds"])&set(jobs[1]["seeds"]))
    check(len(ids)==4,"peers")
    bits=[]
    for f,r in zip(folders,jobs):
        check(r["proof"]==digest(f/"complete.json") and r["masks"]==digest(f/"masks.bin"),"receipt")
        mask=np.fromfile(f/"masks.bin",dtype="u1").reshape(64,8,64)
        bits.append(mask[:,[r["seeds"].index(s) for s in ids]])
    check(np.array_equal(*bits),"private assignment changed")
    proof=audit.compare(*folders,2,ids)
    for seed in ids:
        for u in (1,2):
            a,b=[audit.checkpoint(f/str(seed),u) for f in folders]
            for key in audit.KEYS:check(audit.equal(a[key],b[key]),f"peer state {seed} {u} {key}")
    return dict(exact=True,shared=ids,checks=proof,keys=audit.KEYS,
                slots=[[r["seeds"].index(s) for s in ids] for r in jobs])


def run(root):
    grid=load(root/"results/meter.json")
    private21.verified([load(root/"results"/(n+".json")) for n in ("grid","extension")],grid)
    check(load(root/"results/replay.json")["meter"]==digest(root/"results/meter.json"),"proxy")
    for n in (128,1024,2048,3072,3968,4096):
        d=load(root/"results"/f"rounded-{n}.json")
        check(all(d["summary"][m]["admissible"] for m in ("fixed","mvjt","roundjt")),"width")
    times={}
    for name,spec in plan.pilot().items():
        prior.bind(root/"specs"/(name+".json"),spec)
        rec=root/"records"/(name+".json")
        timer=root/"logs"/(name+".json")
        if not rec.exists():
            t0=time.monotonic()
            prior.subprocess.run([sys.executable,"-B","-u",str(ROOT/"tools/rf_cost_train.py"),
                                  str(root),name],check=True)
            save(timer,dict(process_s=time.monotonic()-t0,record=digest(rec)))
        check(load(rec)["spec"]==spec and load(timer)["record"]==digest(rec),"pilot")
        times[name]=load(timer)["process_s"]
    result={"pilot-"+n:prior.prove(root,"pilot-serial","pilot-"+n) for n in ("dual","auto","rounded","shape")}
    result["pilot-peers"]=compare_peers(root)
    prior.bind(root/"results/pilot-audit.json",dict(proofs=result,times=times,source=digest(__file__)))
    print("pilot",[(k,r["exact"]) for k,r in result.items()],flush=True)
    check(all(r["exact"] for r in result.values()),"pilot proof")


if __name__=="__main__":
    check(os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS") and __debug__,"scope")
    run(Path(sys.argv[1]))
