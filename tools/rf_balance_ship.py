"""One writer, one dedicated Go2 Release. Preserve inputs on network or digest failure."""
from pathlib import Path
import fcntl
import os
import sys
import time
import zipfile
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_behavior_ship_d54 as ship, rf_balance_report as report
from tools.rf_world_state import check,load,save,digest
from tools.rf_balance_campaign import PILOTS

RID=489759571
TAG="rf-go2-balance-20261220"
PLAN="0651709e04417d9b09158c00eccfe98028d975ed780bdc691bd27be9ac455f13"
API="https://api.github.com/repos/"+ship.REPO+"/releases/"+str(RID)
UPLOAD="https://uploads.github.com/repos/"+ship.REPO+"/releases/"+str(RID)+"/assets"
DOWNLOAD="https://github.com/"+ship.REPO+"/releases/download/"+TAG+"/"


class BalanceRelease(ship.Shipment):
    def __init__(self,root):
        self.b=root.resolve(strict=True)
        check(self.b==Path("/root/autodl-tmp/robofidelity-20261217/balance20") and
              digest(self.b/"design.json")==PLAN,"wrong campaign")
        self.plan=load(self.b/"design.json")
        self.out=self.b/"shipping"
        self.lock=(self.out/"writer.lock").open("a")
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.release=ship.Release()
        self.ledger=self.out/"verified.json"
        self.db=load(self.ledger) if self.ledger.exists() else dict(design=PLAN,assets={},waves={},cleaned={})
        check(self.db["design"]==PLAN,"different release")
        self.prior_send=self.db.get("upload_wall_s",0.)
        self.last_error=None
        for k,v in self.db["cleaned"].items():
            if v["state"]=="prepared" and not (self.b/k).exists():v["state"]="unlinked"

    def pilots(self):
        arc=self.out/"pilots.zip"
        if arc.name in self.db["assets"] and not arc.exists():
            check(self.db["assets"][arc.name]["downloaded"],"pilot readback")
            return
        inputs=[self.b/"log/pilot.txt"]
        for k in PILOTS:
            inputs.extend(p for p in sorted((self.b/"checks"/k).rglob("*")) if p.is_file())
        if not arc.exists():
            part=arc.with_suffix(".partial")
            with zipfile.ZipFile(part,"w",compression=zipfile.ZIP_DEFLATED) as z:
                for p in inputs:
                    ship.regular(self.b,p)
                    check(p.suffix in {".json",".jsonl",".pt",".bin",".txt"},"pilot file")
                    z.write(p,self.rel(p))
            part.replace(arc)
        with zipfile.ZipFile(arc) as z:
            check(z.testzip() is None and all(z.read(self.rel(p))==p.read_bytes() for p in inputs),"pilot coverage")
        proof=self.asset(arc,download=True)
        self.remove([(p,digest(p)) for p in inputs if p.suffix==".pt"],arc.name)
        self.remove([(arc,proof["sha256"])],arc.name)

    def deliver(self,w):
        r=self.b
        checkfile=r/"checks"/(w+".json")
        if not checkfile.exists():return
        v=load(checkfile)
        check(v["train"]==digest(r/"records"/checkfile.name) and v["review"]==digest(r/"review"/checkfile.name)
              and v["score"]==digest(r/"analysis"/checkfile.name),"invalid wave")
        rec=load(r/"records"/checkfile.name)
        check(rec["design"]==PLAN and rec["clock"]["rc"]==0 and rec["total_decisions"]==67108864
              and rec["seeds"]==self.plan["waves"][w]["seeds"],"training receipt")
        self.package(w+"-eval")
        self.asset(checkfile,w+"-gates.json")
        for step in (128,384):
            name=f"{w}-probe{step}"
            if not (r/"checks"/(name+"-exposure.json")).exists():return
            self.package(name)
            self.asset(r/"checks"/(name+".json"))
            self.asset(r/"checks"/(name+"-exposure.json"))
            self.parents(w,step,rec)
        self.training(w,rec)
        self.db["waves"][w]=dict(record=digest(r/"records"/checkfile.name),done=ship.now())
        self.report("active")
        ship.say("reviewed and shipped",w)

    def process(self):
        r=self.b
        self.release.refresh()
        check(self.release.auth,"scoped credential required, outputs retained")
        if "pilots.zip" not in self.db["assets"] or (self.out/"pilots.zip").exists():self.pilots()
        for name in ("design","preflight"):
            if name+".json" not in self.db["assets"]:self.asset(r/(name+".json"))
        for w in self.plan["order"]:
            if w in self.db["waves"]:continue
            if (r/"run"/w/"forecast-384.json").exists():self.check_forecast(w)
            for u in (128,384):
                n=f"{w}-probe{u}-exposure.json"
                if n not in self.db["assets"] and (r/"checks"/n).exists():
                    self.asset(r/"checks"/n)
            if (r/"checks"/(w+".json")).exists():
                try:self.deliver(w)
                except Exception as exc:self.error(w,exc)
        for count in (1,2,3,4):
            members=[w for w in self.plan["order"] if self.plan["waves"][w]["cohort"]<count]
            if not all(w in self.db["waves"] for w in members):break
            blocks=list(range(1,count+1)) if count<4 else [3,4]
            reports=[(f"block-{count}.json",[count])]
            if count in (2,4):reports.append((f"paired-{count-1}-{count}.json",blocks))
            if count==4:reports.append(("all-blocks.json",[1,2,3,4]))
            for name,ids in reports:
                if name in self.db["assets"]:continue
                out=self.out/name
                if not out.exists():save(out,report.aggregate(r,ids))
                self.asset(out)
        if len(self.db["waves"])!=48 or not (r/"finished.json").is_file():return False
        check(set(load(r/"finished.json")["waves"])==set(self.db["waves"]),"final coverage")
        self.asset(r/"finished.json")
        self.release.refresh()
        for name,proof in self.db["assets"].items():
            check(self.release.confirm(name,proof["bytes"],proof["sha256"])["id"]==proof["id"],"release drift")
        end=self.out/"shipping-index.json"
        if not end.exists():save(end,dict(design=PLAN,release=RID,assets=self.db["assets"],waves=self.db["waves"],
                                        removed=self.db["cleaned"],source=digest(__file__)))
        self.asset(end)
        return True

    def follow(self):
        while True:
            try:
                self.last_error=None
                if self.process():
                    self.report("complete")
                    return
                self.report("active" if self.last_error is None else "retry")
            except Exception as exc:
                self.error("transfer",exc)
                self.report("retry")
            time.sleep(105)


if __name__=="__main__":
    check(os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    os.umask(0o077)
    with patch.multiple(ship,TAG=TAG,RID=RID,API=API,UPLOAD=UPLOAD,DOWNLOAD=DOWNLOAD,DESIGN=PLAN,RETAIN=set()):
        BalanceRelease(Path(sys.argv[1])).follow()
