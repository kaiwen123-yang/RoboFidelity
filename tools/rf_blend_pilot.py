"""Compare independent two-update processes using identical private masks."""
from pathlib import Path
import json
import sys
import os
import time
import subprocess
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_fuse_queue as old
from tools.rf_world_state import check,load,digest,save
from robofidelity import blend_specs


def run(root):
    results={}
    checks={}
    for name,spec in blend_specs.pilot().items():
        old.bind(root/"specs"/(name+".json"),spec)
        path=root/"records"/(name+".json")
        timer=root/"logs"/(name+".json")
        if not path.exists():
            print("start",name,time.time(),flush=True)
            start=time.monotonic()
            subprocess.run([sys.executable,"-B","-u",str(ROOT/"tools/rf_blend_train.py"),str(root),name],check=True)
            save(timer,dict(seconds=time.monotonic()-start,record=digest(path)))
        data=load(path)
        check(data["spec"]==spec and load(timer)["record"]==digest(path),"pilot")
        blocks=[json.loads(x) for x in (root/"run"/name/"blocks.jsonl").read_bytes().splitlines()]
        results[name]=dict(process=load(timer)["seconds"],loop=data["loop_s"],steps=data["steps_all"],
              mask=data["masks"],warnings=data["warnings"],falls=data["falls"],routes=blocks[-1]["route_counts"],
              reads=blocks[-1]["host_width_reads"],record=digest(path))
        if name!="pilot-olddual":checks[name]=old.prove(root,"pilot-olddual",name)
    old.bind(root/"results/pilot-audit.json",dict(source=digest(__file__),rows=results,proofs=checks))
    print("matched",[(k,v["exact"]) for k,v in checks.items()],flush=True)
    check(all(v["exact"] for v in checks.values()),"trajectory drift")


if __name__=="__main__":
    check(os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS") and __debug__,"GPU")
    run(Path(sys.argv[1]))
