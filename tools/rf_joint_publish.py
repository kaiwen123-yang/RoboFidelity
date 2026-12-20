"""D54 CPU-only publisher. Read only explicitly registered artifacts, no time cutoff."""
import fcntl
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"scripts")]
from tools import rf_behavior_ship_d54 as ship, rf_speed_publish as previous
from tools.rf_world_state import check, load, digest
from robofidelity.joint20 import POINTS

RID = 489819084
TAG = "rf-joint-20261220"
PLAN = "8a27fc902dbe29d4cf8e26aab7e4eeb98a62eb983a681789bd6e608c417a2aaf"
API = f"https://api.github.com/repos/{ship.REPO}/releases/{RID}"
UPLOAD = f"https://uploads.github.com/repos/{ship.REPO}/releases/{RID}/assets"
DOWNLOAD = f"https://github.com/{ship.REPO}/releases/download/{TAG}/"


class Joint(previous.Dispatch):
    def __init__(self,root):
        self.b = root.resolve(strict=True)
        check(self.b==Path("/root/autodl-tmp/robofidelity-20261217/joint20")
              and digest(root/"plan.json")==PLAN, "release scope")
        self.out = self.b/"upload"
        check(self.out.resolve()==self.out, "receipt location")
        self.lock = (self.out/"writer.lock").open("a")
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.release = ship.Release()
        self.ledger = self.out/"verified.json"
        self.db = load(self.ledger) if self.ledger.exists() else dict(design=PLAN,assets={},waves={},cleaned={})
        check(self.db["design"]==PLAN,"registration")
        self.last_error = None
        self.prior_send = self.db.get("upload_wall_s",0.)
        self.plan = load(root/"plan.json")
        self.names = self.plan["smoke"]+self.plan["order"]
        check(len(set(self.names))==len(self.names)==33, "registered units")

    def trial(self,name):
        report = self.b/"results"/(name+".json")
        base = self.b/"run"/name
        record = self.b/"records"/(name+".json")
        spec = self.b/"specs"/(name+".json")
        data, meta, config = load(report), load(record), load(spec)
        done = load(base/"complete.json")
        check(config==meta["spec"] and meta["trial"]==digest(report) and data["name"]==name
              and meta["code"]==self.plan["files"]["tools/rf_joint_train.py"]
              and data["proof"]==digest(base/"complete.json") and data["seeds"]==config["seeds"]
              and data["masks"]==done["masks"]==digest(base/"masks.bin")
              and done["blocks"]==digest(base/"blocks.jsonl") and done["run"]==digest(base/"run.json"), "training")
        files = [record,spec,report]+[base/k for k in ("run.json","complete.json","blocks.jsonl","masks.bin")]
        for s in map(str,data["seeds"]):
            d = base/s
            check(done["logs"][s]==digest(d/"progress.jsonl") and
                  data["actors"][s]==load(d/"result.json")["actor_hash"],"lane binding")
            files.extend(d/k for k in ("start.json","progress.jsonl","result.json","live.json"))
            snapshots = meta["learners"][s]["checkpoints"]
            check(set(map(int,snapshots))=={1,config["updates"],*range(64,config["updates"]+1,64)},"coverage")
            for u,row in sorted(snapshots.items(),key=lambda pair:int(pair[0])):
                f = d/f"update-{int(u):06d}.pt"
                check(digest(f)==row["checkpoint"],"checkpoint drift")
                files.append(f)
        if name not in self.plan["smoke"]:
            receipt = self.b/"done"/(name+".json")
            summary = load(receipt)
            check(summary["record"]==digest(record) and summary["spec"]==config, "receipt")
            files.append(receipt)
            phases = ["train"]
            if config["updates"]==512:
                for u in POINTS:
                    f = self.b/"scores"/f"{name}-{u}.json"
                    check(digest(f)==summary["score_files"][str(u)] and load(f)["solver"]=="fixed","E12 binding")
                    files.append(f)
                    phases.append(str(u))
            for p in phases:
                timing = self.b/"logs"/f"{name}-{p}.json"
                check(load(timing)["log"]==digest(timing.with_suffix(".txt")),"process log")
                files.extend([timing,timing.with_suffix(".txt")])
        self.package_once(name, files)
        self.db["waves"][name] = dict(record=digest(record), verified=ship.now())
        self.report("active")

    def process(self):
        self.release.refresh()
        check(self.release.auth,"waiting for scoped authorization")
        for k in ("grid-4096","grid-512","grid-2048","grid-1024","selection",
                  "p1-audit","p2-audit","promotion","f1-audit","f2-audit","complete"):
            f = self.b/"results"/(k+".json")
            if f.exists() and f.name not in self.db["assets"]:
                self.asset(f,download=True)
        for name in self.names:
            if name in self.db["waves"]:
                continue
            if name in self.plan["smoke"]:
                if not (self.b/"logs/smoke.rc").exists():
                    continue
                check((self.b/"logs/smoke.rc").read_text().strip()=="0", "smoke")
            elif not (self.b/"done"/(name+".json")).exists():
                continue
            self.trial(name)
        final = self.b/"results/complete.json"
        if not final.exists():
            return False
        record = load(final)
        check(record["plan"]==PLAN and set(record["units"]).isdisjoint(record["skipped"])
              and set(record["units"])|set(record["skipped"])==set(self.plan["order"]), "incomplete manifest")
        if set(self.db["waves"])!=set(self.plan["smoke"])|set(record["units"]):
            return False
        check(all(digest(self.b/"done"/(name+".json"))==key for name,key in record["units"].items()),"changed receipts")
        self.release.refresh()
        for name,row in self.db["assets"].items():
            check(row["downloaded"] and self.release.confirm(name,row["bytes"],row["sha256"])["id"]==row["id"],"remote")
        out = self.out/"index.json"
        if not out.exists():
            ship.save(out,dict(tag=TAG,design=PLAN,waves=self.db["waves"],assets=self.db["assets"],
                               skipped=record["skipped"],publisher=digest(__file__)))
        self.asset(out,download=True)
        # Retain checkpoints for repeatable comparisons through the last comparison.
        # Remove only verified, non-terminal intermediates after the whole queue has closed.
        rc = self.b/"logs/queue.rc"
        if not rc.exists() or rc.read_text().strip()!="0":
            return False
        for name in self.db["waves"]:
            r = load(self.b/"records"/(name+".json"))
            targets = []
            for s,learner in r["learners"].items():
                for u,snap in learner["checkpoints"].items():
                    if int(u)!=512:
                        f = self.b/"run"/name/s/f"update-{int(u):06d}.pt"
                        targets.append((f,snap["checkpoint"]))
            self.remove(targets,name+".zip")
        return True


if __name__=="__main__":
    check(os.environ.get("CODEX_HOOK")=="0" and os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","CPU only")
    os.umask(0o077)
    with patch.multiple(ship,TAG=TAG,RID=RID,API=API,UPLOAD=UPLOAD,DOWNLOAD=DOWNLOAD):
        Joint(Path(sys.argv[1])).follow()
