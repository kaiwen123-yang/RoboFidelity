"""Build individually validated CPU bundles, keeping the raw panels separate from the verdicts."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_quality_probe import tag,cases,SEEDS,STEPS,manifest
from tools.rf_world_bundle import archive
from tools.rf_world_state import check,digest,load


def create(root,scope):
    folder=root/"bundles"
    spec=manifest(root)
    def pack(label,files,compress=False):
        archive(root,folder/(label+".zip"),["design.json",*files],compress)
    def verified(role):
        d=load(root/(role+".json"))
        check(not d["failed"],"incomplete "+role)
        files=[]
        for k,h in sorted(d["records"].items()):
            f=("receipts" if role=="probe" else role)+"/"+k+".json"
            check(digest(root/f)==h,"case changed")
            files.append(f)
        return [role+".json",*files]
    if scope=="scores":
        files=verified("targets")+verified("rank")+["models/quality.json","checks/8445-128-L-reserve.json",
               "checks/targets-first.json"]
        pack("measures",files,True)
        data=[]
        for name in sorted(load(root/"targets.json")["records"]):
            f=root/"targets"/(name+".npz")
            check(digest(f)==load(f.with_suffix(".json"))["raw"],"signals changed")
            data.append("targets/"+f.name)
        pack("labels",data)
    elif scope=="probe":
        files=verified("probe")+verified("impact")+["models/quality.json"]
        for group in cases(spec):
            if len(group)>1:files.append("checks/alias-"+tag(*group[0])+".json")
        pack("follow",files,True)
    elif scope=="raw":
        groups=cases(spec)
        for u in STEPS:
            for f in range(4):
                rows=[]
                for group in groups:
                    arm,s,step=group[0]
                    if step!=u or s not in SEEDS[2*f:2*f+2]:continue
                    name=tag(arm,s,u)
                    json="receipts/"+name+".json"
                    raw="raw/"+name+".npz"
                    check(load(root/json)["file"]==digest(root/raw),"raw hash")
                    rows.extend((json,raw))
                pack(f"panel-{u}-{f}",rows)
    elif scope=="train":
        files=verified("train")
        pack("training",[*files,"models/quality.json"],True)
        for u in (128,448):
            weights=[]
            for rel in files[1:]:
                rec=load(root/rel)
                if rec["update"]!=u or rec["method"]=="initial":continue
                path=Path(rel).with_suffix(".pt")
                check(digest(root/path)==rec["checkpoint"],"weight")
                weights.append(str(path))
            check(len(weights)==100,"missing branch weights")
            pack("weights-"+str(u),weights,True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("scope",choices=("scores","probe","raw","train"))
    a=p.parse_args()
    create(a.root,a.scope)
