"""A finite sequence of isolated training waves with CPU verification between waves."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from tools import rf_stage_audit as audit, rf_stage_wave as wave
from tools.rf_six_campaign import load, check
from tools.rf_six_export import archive, filehash, save
from robofidelity.stages import ORDER
from robofidelity.six import digest


def pack(root,arm):
    """Reconcile all checkpoints before publishing a complete wave."""
    record=root/"records"/(arm+"-512.json")
    bundle=root/"records"/(arm+".tar.zst")
    status=root/"full"/(arm+"-verified.json")
    if record.exists():
        r=load(record)
        check(r["method"]==arm and r["update"]==512 and
              r["design"]==digest(root/"design.json") and
              r["complete"]==digest(root/"full"/arm/"complete.json") and
              r["archive"]["sha256"]==filehash(bundle),"record drift")
        return
    r=audit.verify(root,arm,512)
    if not status.exists():
        save(status,r)
    check(load(status)==json.loads(json.dumps(r)),"inconsistent verification")
    r["archive"]=archive(root/"full",arm,bundle)
    save(record,r)
    print("packed",arm,r["archive"],flush=True)


def wait_for(rc):
    while not rc.is_file() or not rc.stat().st_size:
        time.sleep(3)
    return int(rc.read_text().strip())


def campaign(root,first_rc=None):
    check(not (root/"full/finished.json").exists(),"finished campaign")
    design=audit.design(root)
    check(load(root/"checks/reuse.json")["matrix"]==digest(root/"design.json"),"prior work")
    verified={}
    failures=[]
    if first_rc is not None:
        print("waiting for",ORDER[0],flush=True)
        print("first exit",wait_for(first_rc),flush=True)
    for arm in ORDER:
        try:
            timing=root/"logs"/(arm+".time")
            if not timing.exists():
                check(first_rc is None or arm!=ORDER[0],"first wave ended without timing")
                check(audit.design(root)==design,"changed design")
                print("starting",arm,time.time(),flush=True)
                check(wave.run(root,arm)==0,"training failed")
            check(load(timing)["returncode"]==0,"failed process")
            subprocess.run([sys.executable,"-B","-u",__file__,str(root),"--pack",arm],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1"),check=True)
            verified[arm]=digest(root/"records"/(arm+"-512.json"))
        except Exception:
            traceback.print_exc()
            failures.append(arm)
    save(root/"full/finished.json",dict(records=verified,failed=failures,ended=time.time(),
         design=digest(root/"design.json"),queue=digest(__file__),audit=digest(audit.__file__)))
    print("finished",list(verified),failures,flush=True)
    check(not failures,"one or more wave errors")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--first-rc",type=Path,help="existing separately launched first wave")
    group.add_argument("--pack",choices=ORDER)
    args=p.parse_args()
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"independent run")
    if args.pack:
        os.environ["CUDA_VISIBLE_DEVICES"]="-1"
        pack(args.root.resolve(),args.pack)
    else:
        campaign(args.root.resolve(),args.first_rc)
