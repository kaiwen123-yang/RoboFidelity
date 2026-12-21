"""One CPU writer for the private-fork bundles and GPU results of D54 impact21."""
import fcntl
import os
from pathlib import Path
import sys
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_fuse_publish as prior,rf_behavior_ship_d54 as ship,rf_impact_cpu as cpu
from tools.rf_world_state import check,digest,load
from robofidelity import impact21 as interventions

RID=490882958
TAG="rf-impact-20261221"
CPU="44cf61c6c8f9affe5c649794706d6ba7fc9e1575291bfe36b94cde2c91b2ce71"
API=f"https://api.github.com/repos/{ship.REPO}/releases/{RID}"
UPLOAD=f"https://uploads.github.com/repos/{ship.REPO}/releases/{RID}/assets"
DOWNLOAD=f"https://github.com/{ship.REPO}/releases/download/{TAG}/"


class Publisher(prior.Publisher):
    def __init__(self,root):
        self.b=root.resolve(strict=True)
        check(self.b==Path("/root/autodl-tmp/robofidelity-20261217/impact21") and
              digest(self.b/"cpu-plan.json")==CPU,"registration")
        self.cpu=load(self.b/"cpu-plan.json")
        check(self.cpu==cpu.design(self.b),"CPU plan changed")
        self.out=self.b/"upload"
        check(self.out.resolve()==self.out,"linked output")
        self.lock=(self.out/"writer.lock").open("a")
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.release=ship.Release()
        self.ledger=self.out/"verified.json"
        self.db=load(self.ledger) if self.ledger.exists() else dict(design=CPU,assets={},waves={},cleaned={})
        check(self.db["design"]==CPU,"scope")
        self.last_error=None
        self.prior_send=self.db.get("upload_wall_s",0.)

    def branches(self):
        r=self.b/"results"
        for g in interventions.groups():
            name=interventions.key(*g)
            path=self.b/"cpu"/(name+".json")
            if name in self.db["waves"] or not path.is_file():continue
            check(cpu.group(self.b,g,self.cpu)==load(path),"branch proof")
            files=[path]+[self.b/"cpu"/(name+"-"+m+ext) for m in interventions.ARMS
                          for ext in (".json",".pt")]
            self.package_once(name,files)
            self.db["waves"][name]=dict(verified=ship.now(),record=digest(path))
            self.report("active")
        for key in ("branches-04","branches-08","branches-16","branches-24","effects"):
            f=r/(key+".json")
            if f.exists() and f.name not in self.db["assets"]:self.asset(f,download=True)

    def process(self):
        self.release.refresh()
        check(self.release.auth,"waiting for authorization")
        self.branches()
        r=self.b/"results"
        for key in ("control-deep","control-relay","gates","pilot-audit","s1-audit","s2-audit",
                    "selection","q1-audit","q2-audit","complete"):
            f=r/(key+".json")
            if f.exists() and f.name not in self.db["assets"]:self.asset(f,download=True)
        reg=self.b/"plan.json"
        if not reg.exists():return False
        from robofidelity import impact_plan as gp
        self.plan=load(reg)
        check(self.plan["cpu"]==CPU and self.plan["pilot"]==gp.pilot() and self.plan["screen"]==gp.screen()
              and self.plan["pins"]["robofidelity/impact_plan.py"]==digest(gp.__file__),"GPU scope")
        check(self.db.setdefault("gpu",digest(reg))==digest(reg),"GPU plan drift")
        jobs={**self.plan["pilot"],**self.plan["screen"]}
        if (r/"selection.json").exists():
            selection=load(r/"selection.json")
            full=gp.expand(selection)
            check(selection["jobs"]==full and selection["order"]==list(full),"conditional scope")
            jobs.update(full)
        for name,spec in jobs.items():
            if name in self.db["waves"]:continue
            gate=r/"pilot-audit.json" if name in self.plan["pilot"] else self.b/"done"/(name+".json")
            if gate.is_file():self.trial(name,spec)
        for task in ("cpu","effects","queue"):
            rc=self.b/"logs"/(task+".rc")
            if not rc.exists() or rc.read_text().strip()!="0":return False
        if "complete.json" not in self.db["assets"] or "effects.json" not in self.db["assets"]:return False
        end=load(r/"complete.json")
        check(end["plan"]==digest(reg) and set(end["units"])==set(jobs)-set(self.plan["pilot"])
              and all(digest(self.b/"done"/(k+".json"))==v for k,v in end["units"].items()),"coverage")
        if set(self.db["waves"])!=set(jobs)|set(self.cpu["groups"]):return False
        self.release.refresh()
        for k,v in self.db["assets"].items():
            check(v["downloaded"] and self.release.confirm(k,v["bytes"],v["sha256"])["id"]==v["id"],"asset")
        index=self.out/"index.json"
        if not index.exists():
            ship.save(index,dict(tag=TAG,cpu=CPU,plan=digest(reg),program=digest(__file__),
                                 waves=self.db["waves"],assets=self.db["assets"]))
        self.asset(index,download=True)
        for name,spec in jobs.items():
            rec=self.b/"records"/(name+".json")
            check(digest(rec)==self.db["waves"][name]["record"],"proof drift")
            data=load(rec)
            paths=[(self.b/"run"/name/str(s)/f"update-{int(u):06d}.pt",v["checkpoint"])
                for s in spec["seeds"] for u,v in data["learners"][str(s)]["checkpoints"].items() if int(u)!=512]
            self.remove(paths,name+".zip")
        for name in self.cpu["groups"]:
            parent=self.b/"cpu"
            proof=parent/(name+".json")
            check(digest(proof)==self.db["waves"][name]["record"],"parent drift")
            coverage=load(proof)["arms"]
            files=[]
            for arm,info in coverage.items():
                path=parent/(name+"-"+arm+".json")
                check(digest(path)==info["receipt"],"branch drift")
                files.append((path.with_suffix(".pt"),load(path)["checkpoint"]))
            self.remove(files,name+".zip")
        return True


if __name__=="__main__":
    check(os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU only")
    os.umask(0o077)
    with patch.multiple(ship,TAG=TAG,RID=RID,API=API,UPLOAD=UPLOAD,DOWNLOAD=DOWNLOAD):
        Publisher(Path(sys.argv[1])).follow()
