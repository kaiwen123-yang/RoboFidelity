"""Read back each CPU study group, including all five continuation checkpoints."""
import fcntl
import hashlib
import os
from pathlib import Path
import sys
from unittest.mock import patch
import requests
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_behavior_ship_d54 as ship,rf_speed_publish as shipping,rf_exchange_study as study
from tools.rf_world_state import check,load,digest
from robofidelity import exchange22 as plan

RID=492065202
TAG="rf-study-20261222"
PLAN="2217717b21996e1d763108dcd24b77a66221d665bbacaf27e7b64e96d61fa89b"
API=f"https://api.github.com/repos/{ship.REPO}/releases/{RID}"
UPLOAD=f"https://uploads.github.com/repos/{ship.REPO}/releases/{RID}/assets"
DOWNLOAD=f"https://github.com/{ship.REPO}/releases/download/{TAG}/"


class Release(ship.Release):
    def download_check(self,f,name,proof):
        if name.endswith(".zip"):
            # D54 checks the asset digest and ranges. The workstation independently
            # reads every byte and checks every member via rf_exchange_readback.
            return super().download_check(f,name,proof)
        url=f"https://api.github.com/repos/{ship.REPO}/releases/assets/{int(proof['id'])}"
        self.assets[name]=self.call("GET",url)
        check(self.confirm(name,f.stat().st_size,digest(f))==proof,"metadata changed")
        hdr={"Accept":"application/octet-stream","Authorization":"Bearer "+self.auth}
        with self.session.get(url,headers=hdr,allow_redirects=False,stream=True,timeout=(12,40)) as r:
            dst=r.headers.get("Location","")
            check(r.status_code==302 and dst.startswith("https://release-assets.githubusercontent.com/"),
                  "unexpected asset endpoint")
        total=0
        h=hashlib.sha256()
        with requests.Session() as cdn:
            cdn.trust_env=False
            with cdn.get(dst,stream=True,timeout=(12,45),allow_redirects=False) as resp:
                check(resp.status_code==200,"download")
                for part in resp.iter_content(1024*1024):
                    total+=len(part)
                    check(total<=proof["bytes"],"readback too long")
                    h.update(part)
        check(total==proof["bytes"] and h.hexdigest()==proof["sha256"],"full readback")
        return dict(method="full-readback",length=total)


class Dispatch(shipping.Dispatch):
    def __init__(self,root):
        self.b=root.resolve(strict=True)
        check(self.b==Path("/root/autodl-tmp/robofidelity-20261217/study22") and
              digest(self.b/"design.json")==PLAN,"scope")
        self.cfg=load(self.b/"design.json")
        check(self.cfg==study.design(self.b),"source mismatch")
        self.out=self.b/"upload"
        check(self.out.resolve()==self.out,"upload path")
        self.lock=(self.out/"writer.lock").open("a")
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.release=Release()
        self.ledger=self.out/"verified.json"
        self.db=load(self.ledger) if self.ledger.exists() else dict(design=PLAN,assets={},waves={},cleaned={})
        check(self.db["design"]==PLAN,"ledger")
        self.last_error=None
        self.prior_send=self.db.get("upload_wall_s",0.)

    def process(self):
        folder=self.b/"cpu"
        complete=self.b/"results/complete.json"
        todo=[o for o in plan.ORDERS if str(o) not in self.db["waves"] and
              all((folder/(plan.group(s,o)+".json")).is_file() for s in plan.HOLD)]
        if not todo and not complete.exists():return False
        self.release.refresh()
        check(self.release.auth,"scoped authorization needed")
        for o in todo:
            rows={}
            files=[]
            for s in plan.HOLD:
                key=plan.group(s,o)
                p=folder/(key+".json")
                check(load(p)==study.report(self.b,s,o,self.cfg),"reduction")
                rows[key]=digest(p)
                files.append(p)
                files.extend(folder/(key+"-"+arm+ext) for arm in plan.ARMS for ext in (".json",".pt"))
            self.package_once("order-"+str(o),files)
            self.db["waves"][str(o)]=rows
            self.report("active")
        if len(self.db["waves"])!=len(plan.ORDERS) or not complete.is_file():return False
        receipts={n:v for m in self.db["waves"].values() for n,v in m.items()}
        rows=[]
        for k,v in receipts.items():
            p=folder/(k+".json")
            check(digest(p)==v,"receipt drift")
            rows.append(load(p))
        check(load(complete)==dict(plan=PLAN,receipts=receipts,summary=plan.summary(rows)),"full reduction")
        for path in (self.b/"design.json",self.b/"model.json",complete):
            self.asset(path,download=True)
        self.release.refresh()
        for k,v in self.db["assets"].items():
            method="github-sha256-and-byte-ranges" if k.endswith(".zip") else "full-readback"
            check(v["verification"]["method"]==method and
                  self.release.confirm(k,v["bytes"],v["sha256"])["id"]==v["id"],"release changed")
        index=self.out/"index.json"
        if not index.exists():
            ship.save(index,dict(design=PLAN,tag=TAG,assets=self.db["assets"],receipts=receipts))
        self.asset(index,download=True)
        return True


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    os.umask(0o077)
    with patch.multiple(ship,TAG=TAG,RID=RID,API=API,UPLOAD=UPLOAD,DOWNLOAD=DOWNLOAD):
        Dispatch(Path(sys.argv[1])).follow()
