"""Single-writer Release delivery for the D54 next22 receipts. No credential printing, no source cleanup."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_behavior_ship_d54 as ship
from tools.rf_pool import check,read,sha,write

TAG="rf-next22-20261222"
CPU="eeae070caded406b7ce6c0a6c110ebd3412e006879e772aae8ab4ee2109a56f8"
GPU="f37e3479f1f46dd462863c76c9b7ffbc23f7b1c682cc95ea63572b7540e55efd"


def delivery(root):
    d=root/"device"
    plan=read(d/"plan.json")
    yield "preflight",["gates/registration.json","gates/bridge.json","probe/judge-rows.json","probe/judge.json",
        "probe/contact.json","probe/private.json","probe/state10/audit.json","probe/state02/audit.json",
        "probe/paired40/complete.json","probe/paired42/complete.json","probe/softer/complete.json",
        "a/step-cpu.json","a/step-cpu.npz","r0/check-host.json"]
    for s in [*range(968101,968109),*range(968109,968117)]:
        names=[f"bias-{s}-{u}" for u in (64,128,256,384,512)]
        if all((root/"state"/(k+".json")).exists() and read(root/"state"/(k+".json"))["state"]=="done" for k in names):
            yield "bias-"+str(s),["r2/match/"+k[5:]+".npz" for k in names]
    if (root/"gates/r3.json").exists():
        yield "stress",["gates/r3.json",*["r3/"+s+".json" for s in sorted(read(root/"gates/r3.json")["inputs"])]]
    if (root/"gates/r2.json").exists():yield "forecast",["gates/r2.json","r2/products.json"]
    for k,v in plan["jobs"].items():
        state=d/"state"/(k+".json")
        if not state.exists() or read(state)["state"] not in ("done","negative"):continue
        receipt=d/"receipts"/(k+".json")
        r=read(receipt)
        check(r["plan"]==GPU and sha(d/v["evidence"])==r["evidence"],"result drift")
        files=[receipt,d/"clocks"/(k+".json"),d/v["evidence"]]
        if v["kind"] in ("train","refill"):
            base=d/v["output"]
            data=read(base/"complete.json")
            check(sha(base/"blocks.jsonl")==data["blocks"] and sha(base/"run.json")==data["run"],"training evidence")
            files.append(base/"blocks.jsonl")
            for s,meta in sorted(data["learners"].items()):
                check(sha(base/s/meta["checkpoint"]["name"])==meta["checkpoint"]["sha256"],"model drift")
                files.append(base/s/"start.json")
                files.extend(sorted((base/s).glob("update-*.pt")))
        if v["kind"]=="judge":
            raw=(d/v["evidence"]).with_name(k+"-rows.json")
            check(sha(raw)==read(d/v["evidence"])["raw"],"score drift")
            files.append(raw)
        yield k,[f.relative_to(root).as_posix()for f in files]


def archive(root,name,paths):
    out=root/"upload"/(name+".zip")
    check(len(paths)==len(set(paths)) and paths,"empty or duplicate members")
    hashes={}
    for rel in paths:
        f=root/rel
        check(f.resolve()==f and f.is_relative_to(root) and f.suffix in (".pt",".json",".jsonl",".npz"),"path")
        check(ship.regular(root,f).st_size<96*1024**2,"size")
        hashes[rel]=sha(f)
    if not out.exists():
        temp=out.with_suffix(".partial")
        with zipfile.ZipFile(temp,"w") as z:
            for rel in paths:
                info=zipfile.ZipInfo(rel,date_time=(2026,12,22,0,0,0))
                z.writestr(info,(root/rel).read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=2)
            z.writestr("members.json",json.dumps(hashes,sort_keys=True))
        temp.replace(out)
    with zipfile.ZipFile(out) as z:
        check(z.namelist()==paths+["members.json"] and json.loads(z.read("members.json"))==hashes,"archive")
        check(all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in hashes.items()),"payload")
    return out


def summary(root,plan):
    d=root/"device"
    def evidence(k):return read(d/"receipts"/(k+".json"))
    runs={}
    for k,v in plan["jobs"].items():
        f=d/"receipts"/(k+".json")
        if not f.exists():continue
        runs[k]=evidence(k)
        if k.startswith(("b1-","b2-")):
            js=[f"judge-{k}-{u}"for u in (64,128)]
            if not all((d/"receipts"/(j+".json")).exists() for j in js):continue
            a,b=[read(d/plan["jobs"][j]["evidence"])["rows"]for j in js]
            ok=lambda rows:{r["seed"] for r in rows if r["qualified"]}
            runs[k].update(confirmed=len(ok(a)&ok(b)),success=sum(r["strict"] for r in b)/7680,
                           fall=sum(r["fall"] for r in b)/9216,
                           train_and_eval_s=runs[k]["seconds"]+sum(evidence(j)["seconds"]for j in js))
    return dict(tasks=runs,registered=len(plan["jobs"]),gpu_plan=GPU,cpu_plan=CPU,
                scope="Two 128-update development blocks only. No long-run eligibility or controls changed.")


def follow(root):
    folder=root/"upload"
    folder.mkdir(exist_ok=True)
    check(folder.resolve()==folder,"scope")
    lock=(folder/"writer.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=folder/"verified.json"
    db=read(path) if path.exists() else dict(tag=TAG,release=ship.RID,assets={})
    check(db["tag"]==TAG and db["release"]==ship.RID,"ledger")
    api=ship.Release()
    def send(f):
        check(f.name not in db["assets"],"duplicate")
        proof=api.upload(f,f.name,sha(f))
        method=api.download_check(f,f.name,proof)
        check(api.confirm(f.name,proof["bytes"],proof["sha256"])["id"]==proof["id"],"readback")
        db["assets"][f.name]=dict(proof,verification=method,verified=ship.now())
        write(path,db)
        print("verified",f.name,proof["id"],flush=True)
        # Temporary packaging only. Source weights and receipts are retained for dependent work.
        if f.suffix==".zip" and f.parent==folder and f.resolve()==f and sha(f)==proof["sha256"]:f.unlink()
    while True:
        try:
            check(sha(root/"cpu.json")==CPU and sha(root/"device/plan.json")==GPU,"plan drift")
            pending=[(k,v) for k,v in delivery(root) if k+".zip" not in db["assets"]]
            final=all((p/"lanes-complete.json").exists()for p in (root,root/"device"))
            if pending or final:
                api.refresh()
                check(bool(api.auth),"missing scoped authorization")
                for k,paths in pending:
                    send(archive(root,k,paths))
            if final:
                device=read(root/"device/lanes-complete.json")["states"]
                cpus=read(root/"lanes-complete.json")["states"]
                if (all(s=="done" for k,s in cpus.items()if k.startswith("stress-")) and "stress.zip" not in db["assets"]
                   or all(s=="done" for k,s in cpus.items()if k.startswith("bias-")) and "forecast.zip" not in db["assets"]):
                    time.sleep(45)
                    continue
                data=summary(root,read(root/"device/plan.json"))
                data.update(cpu_states=cpus,device_states=device,assets={k:v for k,v in db["assets"].items() if k!="index.json"})
                index=folder/"index.json"
                write(index,data)
                if "index.json" not in db["assets"]:send(index)
                api.refresh()
                for k,r in db["assets"].items():
                    check(api.confirm(k,r["bytes"],r["sha256"])["id"]==r["id"],"asset changed")
                complete=all(s=="done" for s in [*device.values(),*cpus.values()])
                write(folder/"status.json",dict(at=ship.now(),state="complete" if complete else "partial",assets=len(db["assets"])))
                return
            write(folder/"status.json",dict(at=ship.now(),state="active",assets=len(db["assets"])))
        except Exception as exc:
            msg=type(exc).__name__
            if type(exc) in (ValueError,RuntimeError,FileNotFoundError):
                msg+=(" "+str(exc).split("https:")[0][:120])
            print(ship.now(),"deferred",msg,flush=True)
            write(folder/"status.json",dict(at=ship.now(),state="retry",error=msg,assets=len(db["assets"])))
        time.sleep(60)


if __name__=="__main__":
    check(os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU publisher")
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("release",type=int)
    args=p.parse_args()
    check(args.root.resolve()==Path("/root/autodl-tmp/robofidelity-20261217/next22"),"scope")
    os.umask(0o077)
    url=f"https://api.github.com/repos/{ship.REPO}/releases/{args.release}"
    with patch.multiple(ship,TAG=TAG,RID=args.release,API=url,
                        UPLOAD=url.replace("api.github.com","uploads.github.com")+"/assets",
                        DOWNLOAD=f"https://github.com/{ship.REPO}/releases/download/{TAG}/"):
        follow(args.root)
