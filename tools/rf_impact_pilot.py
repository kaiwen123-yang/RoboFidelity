"""Verify all paired PPO pilots and placement with changed partners."""
from pathlib import Path
import os
import sys
import subprocess
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_world_state import check,load,save,digest
from tools import rf_fuse_queue as old,rf_cost_preflight as previous
from robofidelity import impact_specs as design


def run(root):
    trace=load(root/"results/trace.json")
    check(trace["binary"]==digest(root/"lib/pack.so") and len(trace["rows"])==40,"trace")
    times={}
    for name,spec in design.pilot().items():
        old.bind(root/"specs"/(name+".json"),spec)
        dest=root/"records"/(name+".json")
        clock=root/"logs"/(name+".json")
        if not dest.exists():
            print("start",name,time.time(),flush=True)
            t0=time.monotonic()
            subprocess.run([sys.executable,"-B","-u",str(ROOT/"tools/rf_impact_train.py"),str(root),name],
                           check=True)
            save(clock,dict(process_s=time.monotonic()-t0,record=digest(dest)))
        check(load(dest)["spec"]==spec and load(clock)["record"]==digest(dest),"pilot identity")
        times[name]=load(clock)["process_s"]
    proofs={k:old.prove(root,"pilot-serial",k) for k in times if k not in ("pilot-serial","pilot-peers")}
    proofs["pilot-peers"]=previous.compare_peers(root)
    old.bind(root/"results/pilot-audit.json",dict(source=digest(__file__),times=times,proofs=proofs))
    print("pilot",[(k,v["exact"]) for k,v in proofs.items()],flush=True)
    check(all(x["exact"] for x in proofs.values()),"execution divergence")


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"scope")
    run(Path(sys.argv[1]))
