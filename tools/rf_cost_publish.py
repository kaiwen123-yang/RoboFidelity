"""CPU-only, release-bound delivery with verified read-back and dependency-aware retention."""
import fcntl
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_fuse_publish as prior,rf_behavior_ship_d54 as ship
from tools.rf_world_state import check,digest,load
from robofidelity import cost_plan as plan

RID=490725163
TAG="rf-cost-20261221"
PLAN="c2b4e657dc9c1173130b61504f926cad436b64ce8aba367ca7e639983356d6b0"
API=f"https://api.github.com/repos/{ship.REPO}/releases/{RID}"
UPLOAD=f"https://uploads.github.com/repos/{ship.REPO}/releases/{RID}/assets"
DOWNLOAD=f"https://github.com/{ship.REPO}/releases/download/{TAG}/"


class Publisher(prior.Publisher):
    def __init__(self,root):
        self.b=root.resolve(strict=True)
        check(self.b==Path("/root/autodl-tmp/robofidelity-20261217/cost21") and
              digest(self.b/"plan.json")==PLAN,"wrong scope")
        self.plan=load(self.b/"plan.json")
        check(self.plan["screen"]==plan.screen() and self.plan["pilot"]==plan.pilot() and
              self.plan["pins"]["robofidelity/cost_plan.py"]==digest(plan.__file__),"decision")
        self.out=self.b/"upload"
        check(self.out.resolve()==self.out,"linked output")
        self.lock=(self.out/"writer.lock").open("a")
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.ledger=self.out/"verified.json"
        self.release=ship.Release()
        self.db=load(self.ledger) if self.ledger.exists() else dict(design=PLAN,assets={},waves={},cleaned={})
        check(self.db["design"]==PLAN,"ledger scope")
        self.prior_send=self.db.get("upload_wall_s",0.)
        self.last_error=None

    def process(self):
        self.release.refresh()
        check(self.release.auth,"waiting for authorization")
        r=self.b/"results"
        jobs={**self.plan["pilot"],**self.plan["screen"]}
        if (r/"selection.json").exists():
            pick=load(r/"selection.json")
            full=plan.expand(pick)
            check(pick["jobs"]==full and pick["order"]==list(full)
                  and set(full)<=set(self.plan["conditional_order"]),"selection")
            jobs.update(full)
        # Small calibration tables live in source control. Do not zip those tables again.
        if "build-receipt.json" not in self.db["assets"]:
            receipt=self.out/"build-receipt.json"
            if not receipt.exists():
                check(self.plan["binary"]==digest(self.b/"lib/pack.so"),"binary")
                ship.save(receipt,dict(plan=PLAN,binary=self.plan["binary"],program=digest(__file__),
                         sources=self.plan["pins"],evidence=self.plan["evidence"],tag=TAG))
            self.asset(receipt,download=True)
        for key in ("s1-audit","s2-audit","selection","q1-audit","q2-audit","complete"):
            f=r/(key+".json")
            if f.exists() and f.name not in self.db["assets"]:self.asset(f,download=True)
        for name,spec in jobs.items():
            if name in self.db["waves"]:continue
            if name in self.plan["pilot"]:
                if not (r/"pilot-audit.json").exists():continue
                check(load(self.b/"logs"/(name+".json"))["record"]==digest(self.b/"records"/(name+".json")),
                      "pilot clock")
            elif not (self.b/"done"/(name+".json")).exists():
                continue
            self.trial(name,spec)
        rc=self.b/"logs/queue.rc"
        if not rc.exists() or rc.read_text().strip()!="0" or "complete.json" not in self.db["assets"]:
            return False
        end=load(r/"complete.json")
        check(end["plan"]==PLAN and set(end["units"])==set(jobs)-set(self.plan["pilot"])
              and all(digest(self.b/"done"/(k+".json"))==v for k,v in end["units"].items()),"coverage")
        if set(self.db["waves"])!=set(jobs):return False
        self.release.refresh()
        for k,v in self.db["assets"].items():
            check(v["downloaded"] and self.release.confirm(k,v["bytes"],v["sha256"])["id"]==v["id"],"release")
        index=self.out/"index.json"
        if not index.exists():
            ship.save(index,dict(tag=TAG,plan=PLAN,program=digest(__file__),waves=self.db["waves"],
                                assets=self.db["assets"]))
        self.asset(index,download=True)
        for name,spec in jobs.items():
            rec=self.b/"records"/(name+".json")
            check(digest(rec)==self.db["waves"][name]["record"],"record drift")
            data=load(rec)
            paths=[(self.b/"run"/name/str(s)/f"update-{int(u):06d}.pt",v["checkpoint"])
                   for s in spec["seeds"] for u,v in data["learners"][str(s)]["checkpoints"].items() if int(u)!=512]
            self.remove(paths,name+".zip")
        return True


if __name__=="__main__":
    check(os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    os.umask(0o077)
    with patch.multiple(ship,TAG=TAG,RID=RID,API=API,UPLOAD=UPLOAD,DOWNLOAD=DOWNLOAD):
        Publisher(Path(sys.argv[1])).follow()
