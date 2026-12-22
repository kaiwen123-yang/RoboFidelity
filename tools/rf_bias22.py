"""Fixed CPU worklist, independent of the GPU allocation. Read-only inputs."""
from pathlib import Path
import hashlib
import json
import sys
import os

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from robofidelity import next22 as reg


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def build(root):
    tasks=[]
    def add(name,stage,entry,args,file,needs=(),ok=(),py="py40"):
        tasks.append(dict(id=name,stage=stage,lane="cpu",asks=name,needs=list(needs),ok=list(ok),
            run=["{root}/bin/"+py,"-B","-u","{repo}/tools/"+entry+".py",*map(str,args)],
            done=file,tries=1))
    add("step-host","A","rf_fast_check",["cpu","{root}/a/step-cpu.json","--lib","{root}/lib"],
        "a/step-cpu.json",ok=[["passed","==",True]])
    add("check-host","R0","rf_wide_check",["{root}/r0/check-host.json","--device","cpu"],"r0/check-host.json",
        ok=[["passed","==",True]],py="py42")
    sources={}
    seeds=[(key,s) for key,ids in reg.OLD.items() for s in ids]
    for u in (512,64,256,128,384):
        for key,s in seeds:
            ck=f"r2/ck/{key}/{s}/update-{u:06d}.pt"
            if root is not None:
                file=root/ck
                rows=json.loads((root/f"r2/ck/{key}-{u}.json").read_bytes())["rows"]
                values=[r["checkpoint"] for r in rows if int(r["seed"])==s]
                if values!=[sha(file)]*3:raise ValueError(ck)
                sources[ck]=values[0]
            args=["--lib","{root}/lib","--weights","{root}/"+ck]
            if u==512:
                path=f"r3/{s}.json"
                add("stress-"+str(s),"R3","rf_cpu_lane",["stress","{root}/"+path,*args],path,ok=[["complete","==",True]])
            path=f"r2/match/{s}-{u}.npz"
            add(f"bias-{s}-{u}","R2","rf_cpu_lane",["match","{root}/"+path,*args,"--blocks",6],path)
    pins="tools/rf_bias22.py tools/rf_cpu_lane.py tools/rf_lanes.py robofidelity/go2_action.c robofidelity/strict.py robofidelity/go2_fast.py robofidelity/go2_fast.h robofidelity/go2_lane.cpp robofidelity/go2_fast_fill.h robofidelity/go2_fast.cpp".split()
    return dict(schema="rf.lanes.v1",tasks=tasks,root=str(root),repo=str(REPO),isolated_logs=True,strict_edges=True,
                capacity=dict(cores=16,gpu=1,judge=1),min_free_gib=45,deadline=None,inputs=sources,
                pins={k:sha(REPO/k)for k in pins},env=dict(CODEX_HOOK="0",CUDA_VISIBLE_DEVICES="-1"),
                method="MuJoCo C across all matched conditions. Six separate starts per parent checkpoint. No long training.")


if __name__=="__main__":
    folder=Path(sys.argv[1]).resolve(strict=True)
    p=build(folder)
    assert os.getenv("CODEX_HOOK")=="0" and len(p["inputs"])==80
    target=folder/"cpu.json"
    if target.exists():
        if json.loads(target.read_bytes())!=p:raise ValueError("changed CPU registration")
    else:
        with target.open("x") as f:json.dump(p,f,sort_keys=True,indent=1)
    print("CPU",sha(target),len(p["tasks"]))
