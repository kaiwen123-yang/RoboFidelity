"""Paired accuracy preflight, deliberately excludes timing attribution on the shared device."""
from pathlib import Path
import sys
import os
import subprocess
import json
import hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.rf_pool import check,sha,write,read
from tools.rf_cross_bench import partitions,command

def proof(folder):
    import torch as t
    t.set_num_threads(1)
    def digest(x):
        h=hashlib.sha256()
        def add(z):
            if isinstance(z,t.Tensor):
                h.update(str((z.dtype,list(z.shape))).encode())
                h.update(z.contiguous().cpu().numpy().tobytes())
            elif isinstance(z,dict):
                for k in sorted(z,key=str):add(k);add(z[k])
            elif isinstance(z,(list,tuple)):
                for a in z:add(a)
            else:h.update(repr(z).encode()+b'|')
        add(x)
        return h.hexdigest()
    results={}
    for name in ("B1","v3w12","v3w24"):
        states={}
        for j,group in enumerate(partitions(name,1875101)[0]):
            dest=folder/("v3check" if name=="v3w24"else f"{name}-{j}")
            result=read(dest/"complete.json")
            check(result["seeds"]==group and result["updates"]==2,"unmatched")
            for key in map(str,group):
                d=dest/key
                rows=[json.loads(l) for l in (d/"progress.jsonl").read_bytes().splitlines()]
                check(len(rows)==2 and result["log_sha"][key]==sha(d/"progress.jsonl"),"missing logs")
                pair=[]
                for u,row in enumerate(rows,1):
                    p=d/f"update-{u:06d}.pt"
                    check(sha(p)==row["checkpoint"]["sha256"] and row["physics_steps"]==u*32*512*100 and
                          row["optimizer_steps"]==u*32,"training budget")
                    cp=t.load(p,map_location="cpu",weights_only=True)
                    pair.append({k:digest(cp[k])for k in ("actor","critic","aux","logstd","optimizer","rng","cuda_rng",
                                                          "episode_serial","previous_gyro")})
                states[key]=pair
        results[name]=states
    diffs=[]
    for name in ("v3w12","v3w24"):
        for key,expected in results["B1"].items():
            for u,(x,y) in enumerate(zip(expected,results[name][key],strict=True),1):
                if x!=y:diffs.append([name,key,u,[a for a in x if x[a]!=y[a]]])
    write(folder/"v3-proof.json",dict(layouts=list(results),seeds=24,updates=2,fields=9,verified=not diffs,
          checks=2*24*2*9,first=diffs[:1],differences=len(diffs),
          digests={k:digest(v)for k,v in results.items()},timed=False,scope="Short shared-device identity probe"))


if __name__=="__main__":
    folder=Path(sys.argv[1]);base=folder.parent
    check(os.getenv("CODEX_HOOK")=="0" and __debug__,"scope")
    for label in ("B1","v3w12"):
        check(not (base/"next22/handoff/ready.json").exists() and not (base/"behave18/analysis/c04-L_guard.json").exists(),"yield")
        jobs=[]
        for j,seeds in enumerate(partitions(label,1875101)[0]):
            dest=folder/f"{label}-{j}"
            if (dest/"complete.json").is_file():continue
            argv=command(base/"next22/bin/py40","rf_cross_v3.py",dest,2,*seeds)
            with (folder/"logs"/f"{label}-{j}.log").open("xb")as f:
                jobs.append(subprocess.Popen(argv,stdout=f,stderr=subprocess.STDOUT))
        rc=[p.wait()for p in jobs]
        check(not any(rc),"worker")
        print(label,rc,flush=True)
    proof(folder)
