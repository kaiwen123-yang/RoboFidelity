"""Build verified release bundles from a fixed allowlist of experiment files."""
from pathlib import Path
import sys
import argparse

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from tools.rf_world_bundle import archive
from tools.rf_gain_queue import tasks,UNSEEN
from tools.rf_world_state import check,key,load,digest


def files(root,kind,folder):
    entries=[kind+".json"]
    r=load(root/entries[0])
    keys={key(*args) for args in tasks("score" if kind=="hold" else kind)}
    check(not r["failed"] and set(r["records"])==keys and r["design"]==digest(root/"design.json"),kind)
    for k in sorted(keys):
        path=folder+"/"+k+".json"
        check(r["records"][k]==digest(root/path),path)
        entries.append(path)
    return entries


def build(root,scope):
    out=root/"bundles"
    out.mkdir(exist_ok=True)
    if scope=="inputs":
        for u in UNSEEN:
            entries=["design.json"]
            for s,step,p in tasks("score"):
                if step!=u: continue
                name=key(s,u,p)
                receipt=f"receipts/{name}.json"
                data=f"raw/{name}.npz"
                check(load(root/receipt)["file"]==digest(root/data),"raw array")
                entries.extend([data,receipt])
            archive(root,out/f"gain-{u}.zip",entries,False)
        return
    if scope=="evaluation":
        groups=(("collect","receipts"),("labels","labels"),("hold","hold"),("score","score"))
    else:groups=(("closed","closed"),)
    entries=["design.json","models/gain.json"]
    for role,folder in groups:
        entries.extend(files(root,role,folder))
    archive(root,out/("gain-"+scope+".zip"),entries,True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("scope",choices=("inputs","evaluation","closed"))
    args=p.parse_args()
    build(args.root,args.scope)
