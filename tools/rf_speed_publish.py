"""D54 uploader for exactly the registered speed trials. Never reads other run folders."""
from pathlib import Path
from unittest.mock import patch
import fcntl
import json
import hashlib
import os
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_behavior_ship_d54 as ship
from tools.rf_world_state import check,load,digest

RID=489796150
TAG="rf-speed-20261220"
PLAN="edbd4d06daf4f42ef841b0bc5342991f38ff5bf432698fa78b386221630484ac"
API="https://api.github.com/repos/"+ship.REPO+"/releases/"+str(RID)
UPLOAD="https://uploads.github.com/repos/"+ship.REPO+"/releases/"+str(RID)+"/assets"
DOWNLOAD="https://github.com/"+ship.REPO+"/releases/download/"+TAG+"/"


class Dispatch(ship.Shipment):
    def __init__(self,root):
        self.b=root.resolve(strict=True)
        check(self.b==Path("/root/autodl-tmp/robofidelity-20261217/speed20") and
              digest(self.b/"confirmation.json")==PLAN,"scope")
        self.out=self.b/"upload"
        self.lock=(self.out/"writer.lock").open("a")
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.release=ship.Release()
        self.ledger=self.out/"verified.json"
        self.db=load(self.ledger) if self.ledger.exists() else dict(design=PLAN,assets={},waves={},cleaned={})
        check(self.db["design"]==PLAN,"registration")
        self.last_error=None
        self.prior_send=self.db.get("upload_wall_s",0.)
        self.jobs=load(root/"confirmation.json")["matrix"]
        self.pilots=["pulse-solo","pulse-batch","pulse-coarse","pulse-fine","pulse-period","pulse-offset","pulse-raw"]

    def package_once(self,name,files):
        key=name+".zip"
        file=self.out/key
        check(len(files)==len(set(files)),"duplicate members")
        if key in self.db["assets"] and not file.exists():
            check(self.db["assets"][key]["downloaded"],"readback missing")
            return
        hashes={}
        for p in files:
            check(ship.regular(self.b,p).st_size<32*ship.MIB and
                  p.suffix in (".json",".jsonl",".txt",".bin",".pt"),"unexpected source")
            hashes[self.rel(p)]=digest(p)
        if not file.exists():
            part=file.with_suffix(".part")
            with zipfile.ZipFile(part,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
                for p in files:z.write(p,self.rel(p))
            part.replace(file)
        with zipfile.ZipFile(file) as z:
            check(z.namelist()==list(hashes) and all(hashlib.sha256(z.read(k)).hexdigest()==h
                                                     for k,h in hashes.items()),"member mismatch")
        proof=self.asset(file,download=True)
        self.remove([(file,proof["sha256"])],key)
        ship.say("published",key,proof["id"])

    def trial(self,name):
        report=self.b/"results"/(name+".json")
        base=self.b/"run"/name
        r=load(report)
        check(r["proof"]==digest(base/"complete.json") and r["masks"]==digest(base/"masks.bin")
              and r["name"]==name and len(r["actors"])==r["width"],"training binding")
        fields=[base/k for k in ["run.json","complete.json","blocks.jsonl","masks.bin"]]
        done=load(base/"complete.json")
        check(done["blocks"]==digest(base/"blocks.jsonl") and done["run"]==digest(base/"run.json"),"run drift")
        for s in map(str,r["seeds"]):
            d=base/s
            check(digest(d/"progress.jsonl")==done["logs"][s],"progress")
            cp=load(d/"result.json")
            check(cp["actor_hash"]==r["actors"][s],"policy")
            fields.extend(d/k for k in ("start.json","result.json","progress.jsonl","live.json"))
            for step in (1,r["updates"]):
                f=d/f"update-{step:06d}.pt"
                log=json.loads((d/"progress.jsonl").read_bytes().splitlines()[step-1])
                check(digest(f)==log["checkpoint"]["sha256"],"checkpoint")
                fields.append(f)
        self.package_once(name,[report,*fields])
        self.db["waves"][name]=dict(report=digest(report),done=ship.now())
        self.report("active")

    def process(self):
        self.release.refresh()
        check(self.release.auth,"scoped authorization missing; files retained")
        names=self.pilots+list(self.jobs)
        for name in names:
            if name in self.db["waves"]:continue
            if (self.b/"results"/(name+".json")).is_file():self.trial(name)
        for name in ("r1-paired","r2-paired","r3-paired","r4-paired","confirmation-complete","quality"):
            f=self.b/"results"/(name+".json")
            if f.exists() and f.name not in self.db["assets"]:
                self.asset(f)
        if (self.b/"logs/quality.rc").exists() and "quality-panels.zip" not in self.db["assets"]:
            check((self.b/"logs/quality.rc").read_text().strip()=="0","CPU quality failure")
            rows=sorted((self.b/"quality").glob("*.json"))
            check(len(rows)==121,"CPU cases")
            self.package_once("quality-panels",rows)
        if len(self.db["waves"])!=len(names) or not {"quality.json","quality-panels.zip","confirmation-complete.json"}<=self.db["assets"].keys():
            return False
        self.release.refresh()
        for name,row in list(self.db["assets"].items()):
            check(self.release.confirm(name,row["bytes"],row["sha256"])["id"]==row["id"],"changed asset")
        out=self.out/"index.json"
        if not out.exists():ship.save(out,dict(tag=TAG,design=PLAN,assets=self.db["assets"],trials=self.db["waves"]))
        self.asset(out)
        return True

    def follow(self):
        while True:
            try:
                self.last_error=None
                if self.process():
                    self.report("complete")
                    return
                self.report("active")
            except Exception as exc:
                self.error("transfer",exc)
                self.report("retry")
            time.sleep(75)


if __name__=="__main__":
    check(os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    os.umask(0o077)
    with patch.multiple(ship,TAG=TAG,RID=RID,API=API,UPLOAD=UPLOAD,DOWNLOAD=DOWNLOAD):
        Dispatch(Path(sys.argv[1])).follow()
