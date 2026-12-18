"""Offline audit of the six completed waves. Optional archive verification needs zstd."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import rf_six_report as study
from tools.rf_six_campaign import check, load


def audit_archive(base, folder, arm):
    receipt = study.train(base, arm)
    proof = receipt["verified"]
    archive = receipt["archive"]
    name = arm + ".tar.zst"
    check(name == archive["name"], "archive name")
    file = folder/name
    check(file.stat().st_size == archive["bytes"], "archive length")
    sha = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            sha.update(block)
    check(archive["sha256"] == sha.hexdigest(), "archive digest")
    # Read a stream of regular files only. Do not extract files or load Torch pickles.
    expected = {f"{arm}-verified.json":None, f"{arm}/run.json":receipt["run"],
                f"{arm}/complete.json":proof["records"], f"{arm}/blocks.jsonl":proof["schedule_hash"]}
    for seed,learner in receipt["learners"].items():
        prefix = f"{arm}/{seed}/"
        expected[prefix+"start.json"] = None
        expected[prefix+"result.json"] = None
        expected[prefix+"progress.jsonl"] = proof["log"][seed]
        for step,cp in learner["checkpoints"].items():
            expected[prefix+f"update-{int(step):06d}.pt"] = cp["checkpoint"]
    check(len(expected) == archive["files"] == 100, "manifest length")
    records = 0
    with subprocess.Popen(["zstd","-dc",str(file)],stdout=subprocess.PIPE) as p:
        with tarfile.open(fileobj=p.stdout,mode="r|") as t:
            for item in t:
                check(item.isfile() and item.name in expected, "unexpected or duplicate file")
                data = t.extractfile(item).read()
                h = expected.pop(item.name)
                if h:
                    check(hashlib.sha256(data).hexdigest()==h, "bad member "+item.name)
                elif item.name.endswith("-verified.json"):
                    check(json.loads(data)==proof, "receipt mismatch")
                else:
                    seed = item.name.split("/")[1]
                    meta = json.loads(data)
                    check(str(meta["seed"])==seed, "seed")
                    if item.name.endswith("start.json"):
                        check(all(meta[k]==v for k,v in receipt["learners"][seed]["init"].items()), "start")
                    else:
                        check(meta["actor_hash"]==proof["actor"][seed], "actor")
                if item.name.endswith("/progress.jsonl"):
                    rows = [json.loads(line) for line in data.splitlines()]
                    check([r["update"] for r in rows]==list(range(1,513)), "update order")
                    check(rows[-1]["optimizer_steps"]==16384, "optimizer")
                    records += len(rows)
        p.stdout.read()
        check(p.wait()==0 and not expected and records==4096,"incomplete archive")
    print(name,archive["bytes"],sha.hexdigest(),records,flush=True)


def failures(base,arm,step=512):
    """Partition strict failures by the first failed criterion, not by physical cause."""
    rec=load(base/"evaluation"/f"{arm}-{step}.json")
    counts=collections.Counter()
    for row in rec["rows"]:
        study.qualify_row(row)
        valid=(1<<320)-1
        for k in ("full","before","dense_settled","speed","progress","position_ok","exchange_joint"):
            bits=study.mask(row,k)
            counts[k]+=(valid&~bits).bit_count()
            valid &= bits
        counts["pass"]+=valid.bit_count()
    check(sum(counts.values())==7680,"denominator")
    return dict(counts)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archives",type=Path)
    cli.add_argument("--arm",choices=study.ARMS,action="append")
    args=cli.parse_args()
    for arm in args.arm or study.ARMS:
        if args.archives:
            audit_archive(study.BASE,args.archives,arm)
        print(arm,failures(study.BASE,arm))
