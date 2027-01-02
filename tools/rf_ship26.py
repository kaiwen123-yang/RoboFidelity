"""Append-only release of the specified D54 batch. Source evidence is never removed here."""
from pathlib import Path
import hashlib
import json
import os
import re
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.rf_pool import check,sha,write,read

TAG="rf-dev26-20261226"
RID=498099843
ALLOWED={".pt",".json",".jsonl",".npz",".csv",".zst",".txt",".bin",".npy"}


def validate(root):
    end=read(root/"lanes-complete.json")
    plan=read(root/"plan.json")
    check(sha(root/"plan.json")==end["plan"]==read(root/"registration.json")["plan"],"plan")
    check(end["states"].keys()==plan["jobs"].keys(),"scope")
    for k,s in end["states"].items():
        check(s in ("done","negative","blocked","failed","skipped"),"not terminal")
        if s in ("done","negative"):
            receipt=read(root/"receipts"/(k+".json"))
            check(receipt["plan"]==end["plan"] and receipt["job"]==plan["jobs"][k]
                  and receipt["id"]==k and receipt["eligible"]==(s=="done"),"receipt")
    return end


def catalog(root):
    files=[root/x for x in ("registration.json","plan.json","lanes-complete.json","events.jsonl","usage.csv")
           if (root/x).is_file()]
    for name in ("receipts","runs","state"):
        files.extend(f for f in (root/name).rglob("*") if f.is_file() and f.suffix in ALLOWED)
    # Only scientific task logs, no environment files, credentials or executable dumps.
    files.extend(f for f in (root/"logs").glob("*.log") if f.stem in read(root/"plan.json")["jobs"])
    result={}
    for path in sorted(files):
        check(path.resolve()==path and path.is_relative_to(root) and path.stat().st_nlink==1,"file")
        rel=path.relative_to(root).as_posix()
        if path.suffix in (".log",".json",".txt",".jsonl"):
            check(not re.search(rb"github_pat_|gh[pousr]_[A-Za-z0-9]{28,}|BEGIN (?:OPENSSH|RSA) PRIVATE KEY|Authorization: Bearer",
                                path.read_bytes()),"unexpected private string")
        result[rel]=dict(bytes=path.stat().st_size,sha256=sha(path))
    return result


def archive(root,entries,dest):
    if not dest.exists():
        tmp=dest.with_suffix(".partial")
        with zipfile.ZipFile(tmp,"w",allowZip64=True) as f:
            for name,meta in entries.items():
                data=(root/name).read_bytes()
                check(len(data)==meta["bytes"] and hashlib.sha256(data).hexdigest()==meta["sha256"],"changed source")
                info=zipfile.ZipInfo(name,date_time=(2026,12,26,0,0,0))
                f.writestr(info,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=2)
            f.writestr(zipfile.ZipInfo("members.json",date_time=(2026,12,26,0,0,0)),
                       json.dumps(entries,sort_keys=True).encode(),compress_type=zipfile.ZIP_DEFLATED)
        tmp.replace(dest)
    check(dest.stat().st_size < 1950*1024**2,"split into separately registered groups before publication")
    with zipfile.ZipFile(dest) as f:
        check(f.namelist()==[*entries,"members.json"] and json.loads(f.read("members.json"))==entries,"file set")
        for k,v in entries.items():
            check(hashlib.sha256(f.read(k)).hexdigest()==v["sha256"],"archive member")
    return dest


def follow(root):
    import fcntl
    from tools import rf_behavior_ship_d54 as ship
    check(root.name.isalnum() and root.name.endswith(("26", "27", "28", "29", "30", "02")) and root.resolve()==root,"batch path")
    tag, rid = ("rf-dev27-20261227", 499348370) if root.name.endswith("27") else (TAG, RID)
    if root.name.endswith("28"):
        tag, rid = "rf-dev28-20261228", 500578877
    if root.name.endswith("29"):
        tag, rid = "rf-dev29-20261229", 502056457
    if root.name.endswith("30"):
        tag, rid = "rf-dev30-20261230", 503906021
    if root.name.endswith("02"):
        tag, rid = "rf-dev02-20270102", 507523707
    out=root/"upload"
    out.mkdir(exist_ok=True)
    check(out.resolve()==out,"upload path")
    lock=(out/"writer.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not (root/"lanes-complete.json").is_file():
        time.sleep(15)
    end=validate(root)
    db=out/"verified.json"
    dest=out/(root.name+"-"+end["plan"][:12]+".zip")
    ship.RID=rid
    ship.TAG=tag
    ship.API=f"https://api.github.com/repos/{ship.REPO}/releases/{rid}"
    ship.UPLOAD=ship.API.replace("api.github.com","uploads.github.com")+"/assets"
    ship.DOWNLOAD=f"https://github.com/{ship.REPO}/releases/download/{tag}/"
    api=ship.Release()
    if not db.exists():
        entries=catalog(root)
        write(out/"members.json",entries)
        archive(root,entries,dest)
        write(out/"status.json",dict(state="ready",name=dest.name,sha256=sha(dest),files=len(entries)))
    while True:
        try:
            api.refresh()
            if db.exists():
                r=read(db)
                check(r["plan"]==end["plan"] and r["name"]==dest.name and r["tag"]==tag,"ledger")
                check(api.confirm(dest.name,r["bytes"],r["sha256"])["id"]==r["id"],"asset replaced")
            else:
                proof=api.upload(dest,dest.name,sha(dest))
                ver=api.download_check(dest,dest.name,proof)
                api.refresh()
                check(api.confirm(dest.name,proof["bytes"],proof["sha256"])==proof,"readback")
                write(db,dict(**proof,verified=ship.now(),name=dest.name,tag=tag,plan=end["plan"],
                              verification=ver,members=sha(out/"members.json")))
            break
        except (OSError,RuntimeError,ship.requests.RequestException) as error:
            write(out/"status.json",dict(state="retry",at=ship.now(),reason=type(error).__name__))
            time.sleep(45)
    if dest.exists():
        check(dest.resolve()==dest and dest.stat().st_nlink==1 and sha(dest)==read(db)["sha256"],"stage changed")
        dest.unlink()
    write(out/"status.json",dict(state="verified",at=ship.now(),plan=end["plan"],asset=read(db)["id"],
                                all_executed=all(s in ("done","negative") for s in end["states"].values())))
    print(dest.name,read(db)["id"],flush=True)


if __name__=="__main__":
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU only")
    follow(Path(sys.argv[1]).resolve())
