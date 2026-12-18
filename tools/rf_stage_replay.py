"""Recalculate the offline allocation diagnostic from the published learning archive."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from robofidelity.stages import Scheduler,PROFILE
from tools.rf_six_export import filehash
from tools.rf_six_campaign import check,load


def view(blocks):
    return dict(fine=sum(len(b["fine"]) for b in blocks),forced=sum(len(b["forced"]) for b in blocks),
                quarters=[sum(j//8==i for b in blocks for j in b["fine"]) for i in range(4)])


def replay(archive):
    expected=load(ROOT/"data/stages/checks/replay.json")
    old=load(ROOT/"data/six/training/learning-512.json")
    check(filehash(archive)==old["archive"]["sha256"],"archive changed")
    raw=subprocess.check_output(["tar","-xOf",str(archive),"learning/blocks.jsonl"])
    check(hashlib.sha256(raw).hexdigest()==old["verified"]["schedule_hash"]==expected["origin"],"trace")
    check(filehash(ROOT/"robofidelity/stages.py")==expected["scheduler"],"rule")
    rows=[json.loads(v)["block"] for v in raw.splitlines()]
    schedule=Scheduler("adaptive")
    for i,b in enumerate(rows):
        for score in b["risk"]:
            schedule.take(score if i<384 else None)
    check(len(rows)==512 and schedule.index==expected["decision_count"]==16384,"replay length")
    phases=[]
    for u,k in enumerate(PROFILE["adaptive"]):
        section=slice(u*128,(u+1)*128)
        blocks=schedule.blocks[section]
        quotas=[x["quota"] for x in blocks]
        check(all(sum(quotas[j:j+8])==k*8 for j in range(0,128,8)),"unbalanced")
        phases.append(dict(phase=u+1,reference=view(rows[section]),schedule=view(blocks),
                           shifted=sum(q!=k for q in quotas),minimum=min(quotas),maximum=max(quotas)))
    check(phases==expected["phases"],"schedule drift")
    return phases


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("learning_archive",type=Path)
    for phase in replay(p.parse_args().learning_archive):
        print(phase)
