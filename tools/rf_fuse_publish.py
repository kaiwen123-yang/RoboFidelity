"""CPU-only GitHub publisher for the dedicated fusion release. No training dependencies removed early."""
import fcntl
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_speed_publish as previous,rf_behavior_ship_d54 as ship
from tools.rf_world_state import check,digest,load
from robofidelity import fuse_plan as plan

RID=490104931
TAG="rf-fuse-20261220"
PLAN="f0aad74c7aa488711dcb7379f69b97ad76f58f0fb4d7698d10e089eefd023baf"
API=f"https://api.github.com/repos/{ship.REPO}/releases/{RID}"
UPLOAD=f"https://uploads.github.com/repos/{ship.REPO}/releases/{RID}/assets"
DOWNLOAD=f"https://github.com/{ship.REPO}/releases/download/{TAG}/"


class Publisher(previous.Dispatch):
    def __init__(self,root):
        self.b=root.resolve(strict=True)
        check(self.b==Path("/root/autodl-tmp/robofidelity-20261217/fuse20")
              and digest(self.b/"plan.json")==PLAN,"wrong release scope")
        self.plan=load(self.b/"plan.json")
        check(digest(plan.__file__)==self.plan["pins"]["robofidelity/fuse_plan.py"],"decision drift")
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

    def trial(self,name,spec):
        spec_path=self.b/"specs"/(name+".json")
        rec=self.b/"records"/(name+".json")
        data=load(rec)
        folder=self.b/"run"/name
        done=load(folder/"complete.json")
        check(load(spec_path)==spec==data["spec"] and data["source"]==self.plan["pins"]["tools/rf_fuse_train.py"]
              and digest(folder/"complete.json")==data["proof"] and
              all(digest(folder/p)==done[k] for k,p in (("masks","masks.bin"),("blocks","blocks.jsonl"),
                  ("run","run.json"))),"wave identity")
        files=[spec_path,rec]+[folder/k for k in ("run.json","complete.json","blocks.jsonl","masks.bin")]
        for s in map(str,spec["seeds"]):
            d=folder/s
            files.extend(d/k for k in ("start.json","progress.jsonl","live.json","result.json"))
            check(digest(d/"progress.jsonl")==done["logs"][s] and
                  load(d/"result.json")["actor_hash"]==done["actors"][s],"lane")
            snaps=data["learners"][s]["checkpoints"]
            check(set(map(int,snaps))=={1,spec["updates"],*range(64,spec["updates"]+1,64)},"checkpoints")
            for step,r in sorted(snaps.items(),key=lambda kv:int(kv[0])):
                src=d/f"update-{int(step):06d}.pt"
                check(digest(src)==r["checkpoint"],"checkpoint")
                files.append(src)
        if name not in self.plan["pilot"]:
            summary=self.b/"done"/(name+".json")
            result=load(summary)
            check(result["record"]==digest(rec) and result["spec"]==spec,"completion")
            files.append(summary)
            steps=plan.POINTS if spec["updates"]==512 else ()
            for item in ("train",*steps):
                timer=self.b/"logs"/f"{name}-{item}.json"
                check(load(timer)["log"]==digest(timer.with_suffix(".txt")),"timer")
                files.extend((timer,timer.with_suffix(".txt")))
            for step in steps:
                src=self.b/"scores"/f"{name}-{step}.json"
                check(digest(src)==result["score_files"][str(step)] and load(src)["solver"]=="fixed","E12")
                files.append(src)
        self.package_once(name,files)
        self.db["waves"][name]=dict(verified=ship.now(),record=digest(rec))
        self.report("active")

    def process(self):
        self.release.refresh()
        check(self.release.auth,"waiting for authorization")
        r=self.b/"results"
        names=dict(self.plan["pilot"],**self.plan["screen"])
        if (r/"selection.json").exists():
            selected=load(r/"selection.json")
            full=plan.expand(selected)
            check(full==selected["jobs"] and (not full or set(full)==set(self.plan["conditional_order"])),"expansion")
            names.update(full)
        for key in ("control","s1-audit","s2-audit","selection","q1-audit","q2-audit","complete"):
            f=r/(key+".json")
            if f.exists() and f.name not in self.db["assets"]:
                self.asset(f,download=True)
        for name,spec in names.items():
            if name in self.db["waves"]:
                continue
            if name in self.plan["pilot"]:
                if not (r/"pilot-audit.json").exists():continue
            elif not (self.b/"done"/(name+".json")).exists():
                continue
            self.trial(name,spec)
        rc=self.b/"logs/queue.rc"
        if not rc.exists() or rc.read_text().strip()!="0" or "complete.json" not in self.db["assets"]:
            return False
        complete=load(r/"complete.json")
        check(complete["plan"]==PLAN and set(complete["units"])==set(names)-set(self.plan["pilot"])
              and all(digest(self.b/"done"/(k+".json"))==v for k,v in complete["units"].items()),"coverage")
        if set(self.db["waves"])!=set(names):return False
        self.release.refresh()
        for k,v in self.db["assets"].items():
            check(v["downloaded"] and self.release.confirm(k,v["bytes"],v["sha256"])["id"]==v["id"],"release")
        index=self.out/"index.json"
        if not index.exists():
            ship.save(index,dict(tag=TAG,plan=PLAN,program=digest(__file__),waves=self.db["waves"],
                                assets=self.db["assets"]))
        self.asset(index,download=True)
        for name,spec in names.items():
            rec=self.b/"records"/(name+".json")
            check(digest(rec)==self.db["waves"][name]["record"],"verified trial changed")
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
