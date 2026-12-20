"""Ship the Go2-only artifacts from D54. No access to training workspaces for deletion."""
import fcntl
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
import rf_behavior_ship_d54 as ship

TAG="rf-go2-20261220"
RID=489730099
BASE="https://api.github.com/repos/"+ship.REPO+"/releases/"
RAW="https://github.com/"+ship.REPO+"/releases/download/"+TAG+"/"
UP="https://uploads.github.com/repos/"+ship.REPO+"/releases/"+str(RID)+"/assets"
VIDEO={"legacy.mp4":"fa26f90cda56d0f786abd202a7adf0431c0df3436901d22b43f8da22542cc8c2",
       "screen.mp4":"38e0e27e4c71f063e52b7d0798dc095ef2ab6dd9ede3e08c2240f5dadeaebce4"}


def eligible(folder):
    for name,h in VIDEO.items():
        yield folder/name,h
    report=folder/"channels/channels.json"
    if report.exists():
        r=ship.read(report)
        ship.require(len(r["waves"])==26 and len(r["rows"])==624 and
                     r["design"]["screen_design"]==ship.DESIGN,"incomplete channels")
        yield report,ship.digest(report)
    all_cases=folder/"screening-complete.json"
    if all_cases.exists():
        r=ship.read(all_cases)
        ship.require(r["summary"]["waves"]==26 and len(r["rows"])==208,"coverage")
        yield all_cases,ship.digest(all_cases)


def deliver(folder):
    out=folder/"delivery.json"
    index=ship.read(out) if out.exists() else {}
    remote=ship.Release()
    while True:
        try:
            pending=[(f,h) for f,h in eligible(folder) if f.name not in index]
            if pending:
                remote.refresh()
                ship.require(remote.auth,"missing repository authorization")
                for f,h in pending:
                    st=ship.regular(folder,f)
                    ship.require(ship.digest(f)==h and st.st_size<32*ship.MIB,"source")
                    proof=remote.upload(f,f.name,h)
                    proof["verification"]=remote.download_check(f,f.name,proof)
                    proof["time"]=ship.now()
                    index[f.name]=proof
                    ship.save(out,index)
                    print(ship.now(),"verified",f.name,proof["id"],flush=True)
            for name,h in VIDEO.items():
                p=folder/name
                if name in index and p.exists() and index[name]["sha256"]==h:
                    ship.regular(folder,p)
                    remote.refresh()
                    proof=index[name]
                    ship.require(remote.confirm(name,proof["bytes"],h)["id"]==proof["id"] and
                                 proof["verification"]["length"]==8192 and ship.digest(p)==h,"readback")
                    p.unlink()
                    print(ship.now(),"removed verified render",name,flush=True)
            if set(index)==set(VIDEO)|{"channels.json","screening-complete.json"}:
                print(ship.now(),"finished",flush=True)
                return
        except Exception as exc:
            print(ship.now(),"deferred",type(exc).__name__,flush=True)
        time.sleep(90)


if __name__=="__main__":
    f=Path(sys.argv[1]).resolve()
    ship.require(f==Path("/root/autodl-tmp/robofidelity-20261217/audit20") and
                 os.getenv("CUDA_VISIBLE_DEVICES")=="-1" and os.getenv("CODEX_HOOK")=="0","scope")
    with (f/"delivery.lock").open("a") as lock,patch.multiple(ship,TAG=TAG,RID=RID,
            API=BASE+str(RID),UPLOAD=UP,DOWNLOAD=RAW):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deliver(f)
