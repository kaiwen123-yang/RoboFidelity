"""Finite postprocessing queue. Does not touch training, credentials or daily logs."""
from pathlib import Path
import argparse
import datetime
import json
import os
import subprocess
import sys
import time

from rf_six_campaign import ORDER, check, load
from rf_six_evaluate import STEPS
from robofidelity.six import ROOT, digest


def dispatch(job, logfile, parameters):
    start=time.perf_counter()
    print("launch",job,datetime.datetime.now(datetime.timezone.utc).isoformat(),flush=True)
    with logfile.open("xb") as f:
        rc=subprocess.call([sys.executable,"-B","-u",*map(str,parameters)],stdout=f,stderr=subprocess.STDOUT)
    elapsed=time.perf_counter()-start
    status=dict(job=job,returncode=rc,wall_s=elapsed,source=digest(parameters[0]))
    logfile.with_suffix(".status").write_text(json.dumps(status)+"\n")
    print("done",status,flush=True)
    check(rc==0,f"failed {job}")


def wait_for(base,marker,rc_file):
    while not marker.exists():
        if rc_file.exists():
            raise RuntimeError("training ended without producing "+marker.name)
        if (base/"finished.json").is_file():
            raise RuntimeError("unfinished training arm")
        time.sleep(15)
    # Training writes the marker immediately after validation.
    for attempt in range(5):
        try:
            return load(marker)
        except json.JSONDecodeError:
            if attempt==4:
                raise
            time.sleep(.5)


def packages(args):
    for arm in ORDER:
        check((args.base/arm).parent==args.base,"arm path")
        wait_for(args.base,args.base/(arm+"-verified.json"),args.rc)
        out=args.out/(arm+"-512.json")
        if out.exists():
            a=load(out)["archive"]
            check(digest(args.out/a["name"])==a["sha256"],"inconsistent archive")
            continue
        dispatch(arm,args.log/(arm+".log"),[ROOT/"tools/rf_six_export.py","--base",args.base,
                 "--out",args.out,"--arm",arm,"--pack"])


def evaluate(args):
    done=wait_for(args.base,args.base/"finished.json",args.rc)
    check(not done["failed"],"verify all training before evaluation")
    # Prioritize fixed-budget finals. Rotate order for the earlier windows.
    for i,step in enumerate((512,*STEPS[:-1])):
        j=i%len(ORDER)
        for arm in ORDER[j:]+ORDER[:j]:
            key=f"{arm}-{step}"
            out=args.out/f"{key}.json"
            timefile=args.out/f"{key}.time"
            if out.exists():
                check(timefile.exists() and load(timefile)["sha256"]==digest(out),"partial evaluation")
                continue
            params=[ROOT/"tools/rf_six_evaluate.py","--base",args.base,"--out",out,
                    "--arm",arm,"--step",step,"--tmp",args.tmp]
            if step==512:
                params.append("--verify")
            log=args.log/(key+".log")
            dispatch(key,log,params)
            receipt=load(log.with_suffix(".status"))
            receipt["sha256"]=digest(out)
            with timefile.open("x") as f:
                f.write(json.dumps(receipt)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--log",type=Path,required=True)
    p.add_argument("--rc",type=Path,required=True)
    p.add_argument("--tmp",type=Path,default=Path("/dev/shm"))
    p.add_argument("--job",choices=("packages","evaluate"),required=True)
    args=p.parse_args()
    for d in (args.log,args.out):
        d.mkdir(exist_ok=True,parents=True)
    check(os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"independent run")
    (packages if args.job=="packages" else evaluate)(args)
