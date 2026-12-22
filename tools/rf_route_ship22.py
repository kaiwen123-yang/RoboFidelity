"""D54 verified publisher for route22 only. Read final, atomically written JSON files."""
import fcntl
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_behavior_ship_d54 as ship
from tools.rf_pool import read, write, check, sha

TAG="rf-route-20261222"
PLAN="5f040c61cb220564cd012a1f002ac3972d729af30ac7c5e4c3d3e5efaa6a778a"


def offers(root):
    registration=read(root/"registration.json")
    check(registration["plan"]==PLAN==sha(root/"plan.json"),"registration drift")
    yield root/"registration.json"
    for dt in ("0.2","1.0"):
        p=root/("cpu-"+dt+".json")
        if p.exists():
            check(read(p)["dt"]==float(dt),"CPU evidence")
            yield p
    for key,job in registration["jobs"].items():
        p=root/"receipts"/(key+".json")
        if p.exists():
            data=read(p)
            check(data["id"]==key and data["job"]==job and data["plan"]==PLAN,"job mismatch")
            yield p
    final=root/"report.json"
    if final.exists():
        r=read(final)
        check(r["plan"]==PLAN and set(r["states"])==set(registration["jobs"]),"report drift")
        for name,h in r["receipts"].items():
            check(sha(root/"receipts"/(name+".json"))==h,"receipt changed")
        yield final


def follow(root,rid):
    out=root/"upload"
    out.mkdir(exist_ok=True)
    lock=(out/"writer.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    api=ship.Release()
    ledger=out/"verified.json"
    db=read(ledger) if ledger.exists() else dict(tag=TAG,release=rid,assets={})
    check(db["tag"]==TAG and db["release"]==rid,"release changed")
    assets=db["assets"]
    def send(p):
        check(p.resolve()==p and p.name not in assets and p.suffix==".json","invalid upload")
        proof=api.upload(p,p.name,sha(p))
        verified=api.download_check(p,p.name,proof)
        assets[p.name]=dict(proof,verification=verified,verified=ship.now())
        write(ledger,db)
        print("verified",p.name,proof["id"],flush=True)
    while True:
        try:
            files=list(offers(root))
            pending=[p for p in files if p.name not in assets]
            final=root/"report.json"
            end=not pending and "report.json" in assets and final.exists()
            if pending or end:
                api.refresh()
            for p in pending:
                send(p)
            state="active"
            if end:
                report=read(final)
                check(all(assets[k+".json"]["sha256"]==v for k,v in report["receipts"].items()),"remote set")
                index=out/"index.json"
                if not index.exists():
                    write(index,dict(tag=TAG,plan=PLAN,assets={k:v for k,v in assets.items() if k!="index.json"},
                                     counts=report["counts"],coverage_complete=report["coverage_complete"]))
                if "index.json" not in assets:
                    send(index)
                api.refresh()
                for k,v in assets.items():
                    check(api.confirm(k,v["bytes"],v["sha256"])["id"]==v["id"],"asset drift")
                state="complete" if report["coverage_complete"] else "partial"
            write(out/"status.json",dict(at=ship.now(),assets=len(assets),state=state))
            if end:
                return
        except Exception as e:
            msg=type(e).__name__
            if type(e) in (ValueError,RuntimeError):
                msg+=" "+str(e).split("https:")[0][:100]
            print(ship.now(),msg,flush=True)
            write(out/"status.json",dict(at=ship.now(),assets=len(assets),state="retry",error=msg))
        time.sleep(45)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    os.umask(0o077)
    root=Path(sys.argv[1]).resolve()
    check(root==Path("/root/autodl-tmp/robofidelity-20261217/route22"),"D54")
    rid=int(sys.argv[2])
    url=f"https://api.github.com/repos/{ship.REPO}/releases/{rid}"
    with patch.multiple(ship,TAG=TAG,RID=rid,API=url,
                        UPLOAD=url.replace("api.github.com","uploads.github.com")+"/assets",
                        DOWNLOAD=f"https://github.com/{ship.REPO}/releases/download/{TAG}/"):
        follow(root,rid)
