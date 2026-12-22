"""Verified, immutable experiment assets. No old campaign or original model is removed."""
from pathlib import Path
import fcntl
import os
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_behavior_ship_d54 as ship
from tools.rf_ship22 import archive
from tools.rf_pool import read,sha,write,check

RID=492712165
TAG="rf-cross-20261222"
DESIGNS={"cross22":"13925cb257ed29e90e7ba410a9542e4c35d74300e3414e7c007928e605948fa1",
         "cross22b":"ee96365d95ce21983afdb24a0d275977537b79b68fbf18673a55b40b5a7e3dd0"}


def offers(base):
    p=base/"cross22"
    proof=["contact-smoke.json"]
    for mode in ("cpu","cuda"):
        root="replay2/"+mode+"-"
        r=read(p/(root+"audit.json"))
        check(r["passed"],"disagreement")
        for idx,k in enumerate(("independent","fixed","dynamic")):
            file=root+k+".json"
            check(sha(p/file)==r["digests"][idx],"drift")
            proof.append(file)
        proof.append(root+"audit.json")
    yield p,"mixed-verification",proof
    for stage,expected in DESIGNS.items():
        root=base/stage
        manifest=read(root/"aggregate.json")
        check(sha(root/"cpu.json")==manifest["plan"]==expected,"protocol")
        for group in sorted(manifest["arms"]):
            files=[]
            for k,h in sorted(manifest["receipts"].items()):
                if not k.startswith(group+"-"):continue
                rec="results/"+k+".json"
                check(sha(root/rec)==h,"wrong branch")
                row=read(root/rec)
                log="run/"+k+"/progress.jsonl"
                check(sha(root/log)==row["progress"],"progress")
                files.extend([rec,log,"run/"+k+"/start.json"])
                for u,c in sorted(row["checkpoints"].items()):
                    cp=f"run/{k}/u{int(u)}.pt"
                    check(sha(root/cp)==c["sha256"],"checkpoint")
                    files.append(cp)
            check(len(files)==6*len(manifest["arms"][group]["seeds"]),"completeness")
            yield root,stage+"-"+group,files
    if (p/"bench/plan.json").exists():
        plan=read(p/"bench/plan.json")
        for job in plan["tasks"]:
            k=job["id"]
            f=p/"bench/receipts"/(k+".json")
            if f.is_file():
                check(read(f)["plan"]==sha(p/"bench/plan.json"),"benchmark identity")
                files=["bench/receipts/"+k+".json"]
                for name,h in read(f).get("artifacts",{}).items():
                    check(sha(p/name)==h,"benchmark data")
                    files.append(name)
                yield p,"device-"+k,files


def follow(base):
    root=base/"cross22"
    out=root/"upload"
    for name in DESIGNS:
        path=base/name/"upload"
        path.mkdir(exist_ok=True)
        check(path.resolve()==path,"output")
    locked=(out/"writer.lock").open("a")
    fcntl.flock(locked,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ledger=out/"verified.json"
    db=read(ledger) if ledger.exists() else dict(tag=TAG,assets={})
    check(db["tag"]==TAG,"archive mismatch")
    api=ship.Release()
    def send(p):
        check(p.name not in db["assets"],"duplicate")
        proof=api.upload(p,p.name,sha(p))
        test=api.download_check(p,p.name,proof)
        check(api.confirm(p.name,proof["bytes"],proof["sha256"])["id"]==proof["id"],"verification")
        db["assets"][p.name]=dict(proof,verified=ship.now(),verification=test)
        write(ledger,db)
        print("verified",p.name,proof["id"],flush=True)
        if p.suffix==".zip" and p.resolve()==p and p.parent in (base/"cross22/upload",base/"cross22b/upload") and sha(p)==proof["sha256"]:
            p.unlink()
    while True:
        try:
            jobs=[j for j in offers(base) if j[1]+".zip" not in db["assets"]]
            final=root/"bench/report.json"
            if jobs or final.exists():
                api.refresh()
                for p,key,files in jobs:send(archive(p,key,files))
            end=final.exists() and not jobs
            if end:
                if "report.json" not in db["assets"]:send(final)
                index=out/"index.json"
                if not index.exists():
                    write(index,dict(tag=TAG,assets=db["assets"],designs=DESIGNS,
                                     plan=sha(root/"bench/plan.json"),complete=read(final)["complete"]))
                if "index.json" not in db["assets"]:send(index)
                api.refresh()
                for k,v in db["assets"].items():
                    check(api.confirm(k,v["bytes"],v["sha256"])["id"]==v["id"],"release")
            state=("complete" if read(final)["complete"] else "partial") if end else "active"
            write(out/"status.json",dict(state=state,assets=len(db["assets"]),at=ship.now()))
            if end:return
        except Exception as err:
            error=type(err).__name__
            if type(err) in (ValueError,RuntimeError):error+=" "+str(err).split("https:")[0][:100]
            print(ship.now(),error,flush=True)
            write(out/"status.json",dict(at=ship.now(),state="retry",error=error))
        time.sleep(60)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    os.umask(0o077)
    base=Path(sys.argv[1]).resolve()
    check(base==Path("/root/autodl-tmp/robofidelity-20261217"),"D54")
    url=f"https://api.github.com/repos/{ship.REPO}/releases/{RID}"
    with patch.multiple(ship,TAG=TAG,RID=RID,API=url,
            UPLOAD=url.replace("api.github.com","uploads.github.com")+"/assets",
            DOWNLOAD=f"https://github.com/{ship.REPO}/releases/download/{TAG}/"):
        follow(base)
