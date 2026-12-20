"""Publish exact private-world experiments after immutable receipts, with no time cutoff."""
from pathlib import Path
from unittest.mock import patch
import fcntl
import os
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_behavior_ship_d54 as ship,rf_speed_publish as prior
from tools.rf_world_state import check,load,digest

TAG="rf-accel-20261220"
RID=489861252
PLAN="e76d0eec92fd38490152ce639d9f1927ff6e74748b0aa7a6c94d56c271974275"
API=f"https://api.github.com/repos/{ship.REPO}/releases/{RID}"
UPLOAD=f"https://uploads.github.com/repos/{ship.REPO}/releases/{RID}/assets"
DOWNLOAD=f"https://github.com/{ship.REPO}/releases/download/{TAG}/"


class Publisher(prior.Dispatch):
    def __init__(self,root):
        self.b=root.resolve(strict=True)
        check(self.b==Path("/root/autodl-tmp/robofidelity-20261217/accel20")
              and digest(self.b/"plan.json")==PLAN,"scope")
        self.out=self.b/"upload"
        check(self.out.resolve()==self.out,"publisher directory")
        self.lock=(self.out/"writer.lock").open("a")
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.release=ship.Release()
        self.ledger=self.out/"verified.json"
        self.db=load(self.ledger) if self.ledger.exists() else dict(design=PLAN,assets={},waves={},cleaned={})
        check(self.db["design"]==PLAN,"registration")
        self.prior_send=self.db.get("upload_wall_s",0.)
        self.last_error=None
        self.plan=load(self.b/"plan.json")
        self.names=self.plan["smoke"]+self.plan["order"]
        check(len(set(self.names))==len(self.names)==26,"work units")

    def trial(self,name):
        f=self.b/"results"/(name+".json")
        s=self.b/"specs"/(name+".json")
        d=self.b/"run"/name
        meta=load(f)
        spec=load(s)
        end=load(d/"complete.json")
        check(meta["spec"]==spec and meta["proof"]==digest(d/"complete.json") and
              meta["source"]==self.plan["files"]["tools/rf_accel_train.py"] and
              end["actors"]==meta["actors"] and end["masks"]==meta["masks"]==digest(d/"masks.bin")
              and end["run"]==digest(d/"run.json") and end["blocks"]==digest(d/"blocks.jsonl"),"training identity")
        files=[f,s]+[d/k for k in ("run.json","complete.json","blocks.jsonl","masks.bin")]
        if name not in self.plan["smoke"]:
            done=self.b/"done"/(name+".json")
            log=self.b/"logs"/(name+".txt")
            check(self.plan["matrix"][name]==spec and load(done)["report"]==digest(f)
                  and load(done)["log"]==digest(log),"timing")
            files.extend([done,log])
        for seed in map(str,spec["seeds"]):
            a=d/seed
            check(digest(a/"progress.jsonl")==end["logs"][seed] and
                  load(a/"result.json")["actor_hash"]==end["actors"][seed],"lane")
            files.extend(a/k for k in ("start.json","progress.jsonl","result.json","live.json"))
            for u in (1,spec["updates"]):
                p=a/f"update-{u:06d}.pt"
                check(digest(p)==meta["snapshots"][str(p.relative_to(d))],"state")
                files.append(p)
        self.package_once(name,files)
        self.db["waves"][name]=dict(verified=ship.now(),report=digest(f))
        self.report("active")

    def process(self):
        self.release.refresh()
        check(self.release.auth,"waiting for shared authorization")
        for name in self.names:
            if name in self.db["waves"]:
                continue
            if name in self.plan["smoke"]:
                if not (self.b/"results/smoke-audit.json").exists():continue
            elif not (self.b/"done"/(name+".json")).exists():
                continue
            self.trial(name)
        for key in ("layout-audit","test1-audit","test2-audit","complete"):
            file=self.b/"results"/(key+".json")
            if file.exists() and file.name not in self.db["assets"]:
                self.asset(file,download=True)
        rc=self.b/"logs/queue.rc"
        if not rc.exists() or rc.read_text().strip()!="0" or "complete.json" not in self.db["assets"]:
            return False
        final=load(self.b/"results/complete.json")
        check(final["plan"]==PLAN and set(final["done"]).isdisjoint(final["skipped"])
              and set(final["done"])|set(final["skipped"])==set(self.plan["order"]),"coverage")
        if set(self.db["waves"])!=set(self.plan["smoke"])|set(final["done"]):
            return False
        self.release.refresh()
        for k,v in self.db["assets"].items():
            check(v["downloaded"] and self.release.confirm(k,v["bytes"],v["sha256"])["id"]==v["id"],"release")
        index=self.out/"index.json"
        if not index.exists():
            ship.save(index,dict(tag=TAG,plan=PLAN,publisher=digest(__file__),waves=self.db["waves"],
                                 assets=self.db["assets"],skipped=final["skipped"]))
        self.asset(index,download=True)
        # Do not remove checkpoints required by any pending comparison.
        for name,v in self.db["waves"].items():
            f=self.b/"results"/(name+".json")
            check(digest(f)==v["report"],"changed proof")
            snapshots=load(f)["snapshots"]
            targets=[(self.b/"run"/name/k,h) for k,h in snapshots.items()]
            self.remove(targets,name+".zip")
        return True


if __name__=="__main__":
    check(os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    os.umask(0o077)
    with patch.multiple(ship,TAG=TAG,RID=RID,API=API,UPLOAD=UPLOAD,DOWNLOAD=DOWNLOAD):
        Publisher(Path(sys.argv[1])).follow()
