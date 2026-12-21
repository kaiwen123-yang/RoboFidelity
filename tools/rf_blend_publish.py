"""D54 single-writer, checked receipts and full GitHub readback for blend21 only."""
import fcntl
import os
from pathlib import Path
import sys
from unittest.mock import patch
import zipfile
import hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_fuse_publish as earlier,rf_behavior_ship_d54 as ship,rf_blend_cpu as cpu
from tools.rf_world_state import check,digest,load
from robofidelity import order21 as study

RID=491270417
TAG="rf-blend-20261221"
CPU="542b30f50d500d993fd1b55c21a9b36cc83f253a238908bf7979bf6d56937b11"
API=f"https://api.github.com/repos/{ship.REPO}/releases/{RID}"
UPLOAD=f"https://uploads.github.com/repos/{ship.REPO}/releases/{RID}/assets"
DOWNLOAD=f"https://github.com/{ship.REPO}/releases/download/{TAG}/"


class Publisher(earlier.Publisher):
    def __init__(self,root):
        self.b=root.resolve(strict=True)
        check(self.b==Path("/root/autodl-tmp/robofidelity-20261217/blend21")
              and digest(self.b/"cpu-plan.json")==CPU,"scope")
        self.cpu=load(self.b/"cpu-plan.json")
        check(self.cpu==cpu.design(self.b),"CPU source")
        self.out=self.b/"upload"
        check(self.out.resolve()==self.out,"writer")
        self.lock=(self.out/"writer.lock").open("a")
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.release=ship.Release()
        self.ledger=self.out/"verified.json"
        self.db=load(self.ledger) if self.ledger.exists() else dict(design=CPU,assets={},waves={},cleaned={})
        check(self.db["design"]==CPU,"ledger")
        self.last_error=None
        self.prior_send=self.db.get("upload_wall_s",0.)

    def parent(self,s):
        name=f"seed-{s}"
        folder=self.b/"cpu"
        rec=folder/(name+".json")
        if name in self.db["waves"] or not rec.is_file():return
        data=load(rec)
        check(data==cpu.reduce_seed(self.b,s,self.cpu),"parent evidence")
        base=self.b/"parents"
        pid=cpu.parent.key(s,512,4)
        raw=base/"raw"/(pid+".npz")
        receipt=base/"receipts"/(pid+".json")
        check(digest(receipt)==data["origin"] and digest(raw)==load(receipt)["file"],"parent state")
        files=[rec,receipt,raw]+[folder/(n+ext) for n in sorted(data["receipts"]) for ext in (".json",".pt")]
        hashes={}
        for f in files:
            check(ship.regular(self.b,f).st_size<32*ship.MIB and f.suffix in (".npz",".pt",".json"),"file")
            hashes[self.rel(f)]=digest(f)
        key=name+".zip"
        dest=self.out/key
        if not dest.exists() and key not in self.db["assets"]:
            temporary=dest.with_suffix(".partial")
            with zipfile.ZipFile(temporary,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
                for f in files:z.write(f,self.rel(f))
            temporary.replace(dest)
        if dest.exists():
            with zipfile.ZipFile(dest) as z:
                check(z.namelist()==list(hashes) and all(hashlib.sha256(z.read(k)).hexdigest()==v
                      for k,v in hashes.items()),"payload")
            result=self.asset(dest,download=True)
            self.remove([(dest,result["sha256"])],key)
        check(self.db["assets"][key]["downloaded"],"verification")
        self.db["waves"][name]=dict(record=digest(rec),verified=ship.now())
        self.report("active")

    def process(self):
        self.release.refresh()
        check(self.release.auth,"waiting for authorization")
        for s in (*study.DEV,*study.HOLD):self.parent(s)
        r=self.b/"results"
        for key in ("order-model","effects","pool-audit","pilot-audit","gates","s1-audit","s2-audit",
                    "shortlist","r1-audit","r2-audit","selection","q1-audit","q2-audit","complete"):
            f=r/(key+".json")
            if f.is_file() and f.name not in self.db["assets"]:self.asset(f,download=True)
        reg=self.b/"plan.json"
        if not reg.exists():return False
        from robofidelity import blend_plan as gp
        self.plan=load(reg)
        check(self.plan["cpu"]==CPU and self.plan["pilot"]==gp.pilot() and self.plan["screen"]==gp.screen()
              and self.plan["pins"]["robofidelity/blend_plan.py"]==digest(gp.__file__),"GPU plans")
        check(self.db.setdefault("gpu",digest(reg))==digest(reg),"registration drift")
        jobs={**self.plan["pilot"],**self.plan["screen"]}
        if (r/"selection.json").exists():
            pick=load(r/"selection.json")
            full=gp.expand(pick)
            check(full==pick["jobs"] and list(full)==pick["order"],"selection")
            jobs.update(full)
        for k,spec in jobs.items():
            if k in self.db["waves"]:continue
            gate=r/"pilot-audit.json" if k in self.plan["pilot"] else self.b/"done"/(k+".json")
            if gate.exists():self.trial(k,spec)
        for key in ("cpu","queue"):
            rc=self.b/"logs"/(key+".rc")
            if not rc.is_file() or rc.read_text().strip()!="0":return False
        if not {"complete.json","effects.json"}<=set(self.db["assets"]):return False
        final=load(r/"complete.json")
        check(final["plan"]==digest(reg) and set(final["units"])==set(jobs)-set(self.plan["pilot"]) and
              all(digest(self.b/"done"/(k+".json"))==v for k,v in final["units"].items()),"completion")
        if set(self.db["waves"])!=set(jobs)|{f"seed-{s}" for s in study.SEEDS}:return False
        self.release.refresh()
        for k,v in self.db["assets"].items():
            check(v["downloaded"] and self.release.confirm(k,v["bytes"],v["sha256"])["id"]==v["id"],"release")
        index=self.out/"index.json"
        if not index.exists():
            ship.save(index,dict(tag=TAG,cpu=CPU,gpu=digest(reg),program=digest(__file__),
                                 waves=self.db["waves"],assets=self.db["assets"]))
        self.asset(index,download=True)
        # Never touch the original 512-round parents. Only retire covered branch
        # weights after both study owners no longer need those exact checkpoints.
        for s in study.SEEDS:
            name=f"seed-{s}"
            path=self.b/"cpu"/(name+".json")
            check(digest(path)==self.db["waves"][name]["record"],"seed")
            paths=[]
            for k,v in load(path)["receipts"].items():
                f=path.parent/(k+".json")
                check(digest(f)==v,"branch")
                paths.append((f.with_suffix(".pt"),load(f)["checkpoint"]))
            self.remove(paths,name+".zip")
        for k,spec in jobs.items():
            p=self.b/"records"/(k+".json")
            check(digest(p)==self.db["waves"][k]["record"],"record")
            paths=[(self.b/"run"/k/s/f"update-{int(u):06d}.pt",v["checkpoint"])
                   for s,a in load(p)["learners"].items() for u,v in a["checkpoints"].items() if int(u)!=512]
            self.remove(paths,k+".zip")
        return True


if __name__=="__main__":
    check(os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    os.umask(0o077)
    with patch.multiple(ship,TAG=TAG,RID=RID,API=API,UPLOAD=UPLOAD,DOWNLOAD=DOWNLOAD):
        Publisher(Path(sys.argv[1])).follow()
