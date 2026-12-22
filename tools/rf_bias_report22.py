"""Freeze the CPU forecast before opening any ladder E12 verdict or public result."""
from pathlib import Path
import sys
import time
import os
import json
from collections import Counter,defaultdict
import hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from robofidelity import next22 as reg
from tools import rf_cpu_lane as lane


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())


def freeze(root):
    import numpy as np
    dest=root/"gates/r2.json"
    manifest=read(root/"cpu.json")
    parents=[(key,s,u) for key,ss in reg.OLD.items() for s in ss for u in reg.MATCH]
    files=[]
    failures=Counter()
    for group,s,u in parents:
        f=root/f"r2/match/{s}-{u}.npz"
        with np.load(f,allow_pickle=False) as x:
            if (int(x["seed"]),int(x["update"]),int(x["worlds"]))!=(s,u,512):raise ValueError(f)
            key=f"r2/ck/{group}/{s}/update-{u:06d}.pt"
            if str(x["weights"])!=manifest["inputs"][key] or str(x["program"])!=manifest["pins"]["tools/rf_cpu_lane.py"]:
                raise ValueError("source drift")
            info=json.loads(str(x["info"]))
            cases={(r["block"],r["name"]) for r in info}
            if cases!={(i,k) for i in range(6) for k in ("H",*reg.PREDICT)} or len(info)!=len(cases):raise ValueError("missing fork")
            failures.update(r["name"] for r in info if "invalid" in r)
        files.append(f)
    products=root/"r2/products.json"
    lane.summary(files,products)
    if list((root/"device/verdict").glob("**/*.json")):raise ValueError("verdict opened before forecast")
    report=reg.summarize(read(products)["rows"],failures)
    lane.save(dest,dict(at=time.time(),schema="rf.conditional22.1",program=sha(Path(__file__)),inputs=sha(products),
             plan=sha(root/"cpu.json"),criteria=reg.BANDS,order=["cosine","norm_ratio","variance_ratio","bias2_ratio","paired2_ratio"],
             labels=report,scope="Frozen mechanistic predictions. Unresolved and unstable are distinct from adverse.",
             frozen=True,complete=len(files)==80))


def contact(root):
    rows=defaultdict(Counter)
    seen={}
    for group,ids in reg.OLD.items():
        for s in ids:
            f=root/f"r3/{s}.json"
            a=read(f)
            if not a["complete"] or a["seed"]!=s or a["update"]!=512 or a["weights"]!=sha(root/f"r2/ck/{group}/{s}/update-000512.pt"):
                raise ValueError(f)
            seen[s]=sha(f)
            for k,v in a["rows"].items():
                cond,step=k.split("-")
                if step=="e02":continue
                ref=a["rows"][cond+"-e02"]
                if ref["out_of"]!=v["out_of"]:raise ValueError("denominator")
                changed=(int(v["mask"],16)^int(ref["mask"],16)).bit_count()
                rows[k].update(policies=1,commands=v["out_of"],differ=changed,
                               success=v["strict"],fine_success=ref["strict"],falls=v["fall"],
                               fine_falls=ref["fall"],warnings=v["warnings"]+ref["warnings"])
    lane.save(root/"gates/r3.json",dict(inputs=seen,rows=dict(rows),complete=True,scope="CPU stress screen only"))


def run(root):
    todo={"r2":("bias-",freeze),"r3":("stress-",contact)}
    while todo:
        for k,(prefix,fn) in list(todo.items()):
            if (root/f"gates/{k}.json").is_file():
                del todo[k]
                continue
            names=[x["id"] for x in read(root/"cpu.json")["tasks"] if x["id"].startswith(prefix)]
            state=[read(f)["state"] if (f:=root/f"state/{n}.json").exists() else "waiting" for n in names]
            if state and all(q=="done" for q in state):
                fn(root)
                print("complete",k,len(names),flush=True)
                del todo[k]
            elif any(q in ("failed","blocked","negative") for q in state):
                print("incomplete",k,Counter(state),flush=True)
                del todo[k]
        if todo:time.sleep(30)


if __name__=="__main__":
    if not __debug__ or os.getenv("CODEX_HOOK")!="0" or os.getenv("CUDA_VISIBLE_DEVICES")!="-1":raise ValueError("CPU only")
    run(Path(sys.argv[1]))
