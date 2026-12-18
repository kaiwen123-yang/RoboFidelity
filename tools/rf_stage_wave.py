"""One timed eight-policy wave; time includes its own process start and exit."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from robofidelity.stages import ORDER
from robofidelity.six import digest
from robofidelity.rf_train import require


def run(root,arm):
    require(os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"standalone run required")
    trainer=ROOT/"tools/rf_stage_train.py"
    out=root/"full"/arm
    require(not out.exists(),"already started")
    with (root/"logs"/(arm+".log")).open("xb") as f:
        start=time.time()
        clock=time.perf_counter()
        rc=subprocess.call([sys.executable,"-u","-B",str(trainer),"--arm",arm,"--out",str(out)],stdout=f,
                           stderr=subprocess.STDOUT)
        wall=time.perf_counter()-clock
    record=dict(method=arm,started=start,ended=time.time(),process_s=wall,returncode=rc,
                launcher=digest(__file__),trainer=digest(trainer))
    with (root/"logs"/(arm+".time")).open("x") as f:
        f.write(json.dumps(record)+"\n")
    print(record,flush=True)
    return rc


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("arm",choices=ORDER)
    a=p.parse_args()
    raise SystemExit(run(a.root.resolve(),a.arm))
