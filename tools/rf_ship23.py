"""Independent, append-only GitHub Release transfer of signed research evidence."""
import fcntl
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_behavior_ship_d54 as ship
from tools.rf_ship22 import archive
from tools.rf_long23 import STEPS
from tools.rf_report23 import CPU,GPU
from tools.rf_pool import check,read,write,sha

TAG="rf-long23-20261223"


SCALE="25af74c5fac0583472a1db3adcc95f7b327fc4efa520c305fac4cc78242158f2"


def scale_data(root):
    scale=root.parent/"scale23"
    check(sha(scale/"plan.json")==SCALE==read(scale/"registration.json")["plan"],"scale plan")
    end=read(scale/"lanes-complete.json")
    check(end["plan"]==SCALE,"scale handoff")
    rows={}
    for k,job in read(scale/"plan.json")["jobs"].items():
        if end["states"][k] not in ("done","negative"):
            continue
        row=read(scale/f"receipts/{k}.json")
        check(row["plan"]==SCALE and row["job"]==job and row["id"]==k,"scale identity")
        check((end["states"][k]=="done")==row["eligible"],"scale verdict")
        rows[k]=row
    return dict(plan=SCALE,coverage=len(rows)==36,states=end["states"],records=rows)


def packs(root,assets):
    cpu=root.parent/"long23cpu"
    check(sha(root/"plan.json")==GPU and sha(cpu/"cpu.json")==CPU,"input drift")
    if "scale.json" not in assets:
        spec=read(root.parent/"scale23/registration.json")
        check(spec["plan"]==SCALE,"scale identifier")
        write(root/"upload/scale.json",spec)
        yield root/"upload/scale.json"
    for name in ("registration.json","warp-true.json","warp-false.json"):
        if name not in assets:
            yield root/name
    if "pilot.zip" not in assets:
        yield archive(root,"pilot",[f"pre/{k}{tail}.json"for k in ("smoke","v3smoke")for tail in ("","-rows")])
    if (cpu/"report.json").exists() and "robots.zip" not in assets:
        rows=read(cpu/"report.json")
        files=["report.json"]
        for name,state in sorted(rows["states"].items()):
            if state!="done":
                continue
            info=read(cpu/f"results/{name}.json")
            files.extend([f"results/{name}.json",f"run/{name}/progress.jsonl",f"run/{name}/start.json"])
            for u,item in info["checkpoints"].items():
                rel=f"run/{name}/u{u}.pt"
                check(sha(cpu/rel)==item["sha256"],"robot weights")
                files.append(rel)
        yield archive(cpu,"robots",files)
    order=read(root/"registration.json")["order"]
    for name in order:
        path=root/"receipts"/(name+".json")
        if not path.is_file():
            continue
        rec=read(path)
        check(rec["verified"] and rec["plan"]==GPU and rec["id"]==name,"key")
        if name+".zip" not in assets and (root/f"audit/{name}.json").exists():
            check(read(root/f"audit/{name}.json")["receipt"]==sha(path),"training summary")
            files=[f"receipts/{name}.json",f"audit/{name}.json"]
            for part in sorted({v["part"] for v in rec["models"].values()}):
                folder=f"train/{name}/{part}"
                files.extend(folder+"/"+fn for fn in ("blocks.jsonl","complete.json","run.json"))
            for seed,r in sorted(rec["models"].items()):
                folder=f"train/{name}/{r['part']}/{seed}"
                files.append(folder+"/start.json")
                if rec["job"]["kind"]=="v3":
                    files.extend(folder+"/"+fn for fn in ("progress.jsonl","result.json"))
                for u,h in sorted(r["ck"].items()):
                    file=f"{folder}/update-{int(u):06d}.pt"
                    check(sha(root/file)==h,"training weights")
                    files.append(file)
            yield archive(root,name,files)
        for u in STEPS:
            pack=f"{name}-e{u}"
            if pack+".zip" in assets:
                continue
            keys=[f"{pack}-{i}" for i in range(3)]
            if all((root/f"receipts/{k}.json").is_file() for k in keys):
                files=[]
                for k in keys:
                    row=read(root/f"receipts/{k}.json")
                    check(row["plan"]==GPU and row["verified"] and row["id"]==k,"judgement")
                    for part,field in (("","score"),("-rows","raw")):
                        f=f"eval/{k}{part}.json"
                        check(sha(root/f)==row[field],"evaluation binding")
                        files.append(f)
                    files.append(f"receipts/{k}.json")
                yield archive(root,pack,files)
        out=root/f"scores/{name}.json"
        if out.is_file() and out.name not in assets:
            yield out
    for name in ("block1.json","block2.json","report.json"):
        p=root/name
        if p.is_file() and name not in assets:
            yield p


    if (root.parent/"scale23/lanes-complete.json").exists() and "scale-results.json" not in assets:
        write(root/"upload/scale-results.json",scale_data(root))
        yield root/"upload/scale-results.json"


def follow(root,rid):
    out=root/"upload"
    cpu=root.parent/"long23cpu"
    for d in (out,cpu/"upload"):
        d.mkdir(exist_ok=True)
        check(d.resolve()==d,"output")
    owner=(out/"writer.lock").open("a")
    fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ledger=out/"verified.json"
    db=read(ledger) if ledger.exists() else dict(tag=TAG,release=rid,assets={})
    check(db["tag"]==TAG and db["release"]==rid,"release")
    api=ship.Release()
    def send(path):
        name=path.name
        check(path.resolve()==path and name not in db["assets"],"duplicate")
        proof=api.upload(path,name,sha(path))
        verification=api.download_check(path,name,proof)
        db["assets"][name]=dict(proof,verified=ship.now(),verification=verification)
        write(ledger,db)
        print("verified",name,proof["id"],flush=True)
        if path.suffix==".zip" and path.parent in (out,cpu/"upload") and sha(path)==proof["sha256"]:
            path.unlink()  # only the new, verified staging ZIP, never a source or a checkpoint

    while True:
        try:
            sent=False
            for path in packs(root,db["assets"]):
                if not sent:
                    api.refresh()
                send(path)
                sent=True
            final=root/"report.json"
            if not sent and final.exists() and "report.json" in db["assets"] and "scale-results.json" in db["assets"]:
                r=read(final)
                complete=r["complete"] and r["cpu_complete"] and read(out/"scale-results.json")["coverage"]
                if complete:
                    check(len(set(db["assets"])-{"index.json"})==230,"incomplete inventory")
                api.refresh()
                for k,item in db["assets"].items():
                    check(api.confirm(k,item["bytes"],item["sha256"])["id"]==item["id"],"release drift")
                index=out/"index.json"
                if not index.exists():
                    write(index,dict(plan=GPU,cpu=CPU,scale=SCALE,complete=complete,assets=db["assets"]))
                if "index.json" not in db["assets"]:
                    send(index)
                write(out/"status.json",dict(at=ship.now(),state="complete" if complete else "partial",
                                              assets=len(db["assets"])))
                return
            write(out/"status.json",dict(at=ship.now(),state="active",assets=len(db["assets"])))
        except Exception as exc:
            msg=type(exc).__name__
            if type(exc)in (ValueError,RuntimeError):
                msg+=" "+str(exc).split("https:")[0][:100]
            print(ship.now(),msg,flush=True)
            write(out/"status.json",dict(at=ship.now(),state="retry",error=msg,assets=len(db["assets"])))
        time.sleep(45)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    os.umask(0o077)
    folder=Path(sys.argv[1]).resolve()
    check(folder==Path("/root/autodl-tmp/robofidelity-20261217/long23"),"D54")
    rid=int(sys.argv[2])
    url=f"https://api.github.com/repos/{ship.REPO}/releases/{rid}"
    with patch.multiple(ship,TAG=TAG,RID=rid,API=url,
                        UPLOAD=url.replace("api.github.com","uploads.github.com")+"/assets",
                        DOWNLOAD=f"https://github.com/{ship.REPO}/releases/download/{TAG}/"):
        follow(folder,rid)
