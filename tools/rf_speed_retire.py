"""Verify archived short-run checkpoints. Do not touch full waves, inputs, or reports."""
import fcntl
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"scripts")]
from tools import rf_speed_publish as speed, rf_balance_ship as balance, rf_behavior_ship_d54 as ship
from tools.rf_world_state import check, digest, load


def coverage(root):
    check(root==Path("/root/autodl-tmp/robofidelity-20261217/speed20") and root.resolve()==root
          and digest(root/"confirmation.json")==speed.PLAN, "fixed scope")
    for k in ("confirm","publish","quality","update"):
        check((root/"logs"/(k+".rc")).read_text().strip()=="0","unclosed run "+k)
    check(load(root/"upload/status.json")["state"]=="complete","transfer pending")
    a = load(root/"upload/verified.json")
    b = load(root.parent/"balance20/shipping/verified.json")
    check(a["design"]==speed.PLAN and b["design"]==balance.PLAN and len(a["waves"])==30, "release binding")
    completed = load(root/"upload/index.json")
    check(completed["trials"]==a["waves"] and digest(root/"upload/index.json")==a["assets"]["index.json"]["sha256"],
          "index drift")
    sets = []
    for name,meta in a["waves"].items():
        report = root/"results"/(name+".json")
        check(digest(report)==meta["report"] and name==load(report)["name"],"short report")
        folder = root/"run"/name
        check(load(report)["proof"]==digest(folder/"complete.json"),"short binding")
        sets.append((folder,name+".zip",speed,a))
    for arm in ("L_q50","N_q50"):
        sets.append((root/"run"/arm/"checks"/arm,"pilots.zip",balance,b))
    groups = {}
    for folder,asset,project,ledger in sets:
        proof = ledger["assets"][asset]
        check(proof["downloaded"] and proof["verification"]["method"]=="github-sha256-and-byte-ranges","readback")
        end = load(folder/"complete.json")
        check(digest(folder/"run.json")==end["run"] and digest(folder/"blocks.jsonl")==end["blocks"],"training drift")
        plan = load(folder/"run.json")
        check(plan["updates"] in (4,8) and len(plan["seeds"]) in (1,8), "short probes only")
        group = groups.setdefault(asset,dict(proof=proof,tag=project.TAG,files={}))
        for seed in map(str,plan["seeds"]):
            f = folder/seed/"progress.jsonl"
            check(digest(f)==end["logs"][seed], "learner log")
            rows = [json.loads(line) for line in f.read_bytes().splitlines()]
            for step in (1,plan["updates"]):
                file = folder/seed/f"update-{step:06d}.pt"
                expected = rows[step-1]["checkpoint"]["sha256"]
                if project is balance:
                    original = str(file.relative_to(root/"run"/folder.name))
                    row = ledger["cleaned"][original]
                    check(row["asset"]==asset and row["state"]=="unlinked" and row["sha256"]==expected,
                          "profiling repetition is not an archived duplicate")
                rel = str(file.relative_to(root))
                if file.exists():
                    ship.regular(root,file)
                    check(digest(file)==expected, "changed checkpoint")
                group["files"][rel] = expected
    return groups


def execute(root,apply):
    # Separate retirement ledger. Never mutate either original publisher's ledger.
    groups = coverage(root)
    log = root/"upload/short-retirement.json"
    x = object.__new__(ship.Shipment)
    x.b = root
    x.ledger = log
    x.prior_send = 0.
    x.db = load(log) if log.exists() else dict(assets={},cleaned={},design=speed.PLAN)
    check(x.db["design"]==speed.PLAN, "scope")
    count = size = 0
    for project in (speed,balance):
        with patch.multiple(ship,**{k:getattr(project,k) for k in ("RID","TAG","API","UPLOAD","DOWNLOAD")}):
            x.release = ship.Release()
            x.release.refresh()
            for asset,group in groups.items():
                if group["tag"]!=project.TAG:
                    continue
                proof = group["proof"]
                check(x.release.confirm(asset,proof["bytes"],proof["sha256"])["id"]==proof["id"],"release drift")
                x.db["assets"][asset] = proof
                targets = []
                for k,h in group["files"].items():
                    f = root/k
                    if not f.exists():
                        check(x.db["cleaned"][k]["sha256"]==h,"unaccounted missing file")
                        continue
                    count += 1
                    size += f.stat().st_size
                    targets.append((f,h))
                if apply and targets:
                    x.remove(targets,asset)
    print("verified",len(groups),"archives",count,"files",size,"bytes", "applied" if apply else "dry-run")


if __name__=="__main__":
    check(os.environ.get("CODEX_HOOK")=="0" and os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    root = Path(sys.argv[1])
    with (root/"upload/writer.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(root,sys.argv[2:]==["--apply"])
