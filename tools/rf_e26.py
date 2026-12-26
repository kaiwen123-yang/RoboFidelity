"""Full 24-actor E12 with unchanged 384-wide actor calls. Only replay and scoring execution vary."""
from __future__ import annotations

import concurrent.futures
import hashlib
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_pool import check,read,write,sha
from tools.rf_reconcile26 import GPU,signature,score

MODES=("serial","workers","captured")
CPU_WORKERS=6


def jobs(root):
    old=root.parent/"long23"
    d={}
    keys=[]
    for b in (1,2):
        for mode in (MODES if b==1 else MODES[::-1]):
            parent=f"b{b}-"+("v8" if b==1 else "tile02")
            step=448 if b==1 else 512
            key=f"judge-{b}-{mode}"
            keys.append(key)
            d[key]=dict(kind="batch",python="py40",block=b,parent=parent,step=step,mode=mode,
                       train=sha(old/f"receipts/{parent}.json"))
    d["select"]=dict(kind="select",cpu=True,python="py40",needs=keys)
    return d


def wrap(original):
    """Capture only the 72 independent network evaluations. Leave the plant graph untouched."""
    def runner(legacy,matrix,observe):
        import torch as t
        run=original(legacy,matrix,observe)
        def panel(sim,actor,arm,name,path):
            calls=0
            graph=None
            x=y=None
            def evaluate(obs):
                nonlocal calls,graph,x,y
                calls+=1
                if calls<=4:
                    return actor(obs)
                if graph is None:
                    x=obs.clone()
                    t.cuda.synchronize()
                    graph=t.cuda.CUDAGraph()
                    with t.cuda.graph(graph):
                        y=actor(x)
                else:
                    x.copy_(obs)
                graph.replay()
                return y
            result=run(sim,evaluate,arm,name,path)
            check(calls==1200,"frozen actors and mirrored probes")
            return result
        return panel
    return runner


def process(run,out,pairs,mode):
    import numpy as np
    import torch as t
    import mujoco,mujoco_warp,warp
    from p02x import gpu
    from p03 import cmd_eval
    from p04.e12_eval import schedule
    from tools import rf_six_evaluate as judge,rf_wide_eval as api
    from tools.rf_worker23 import policies
    from tools.rf_six_report import qualify_row
    check(mode in MODES and len(pairs)==len(set(pairs))==24,"24 unique actor/update pairs")
    check((mujoco.__version__,mujoco_warp.__version__,warp.__version__)==("4.0.0","4.0.0","1.20.0"),"stack")
    check(sha(Path(judge.__file__))==api.PIN and not out.exists(),"scorer drift or existing output")
    t.set_num_threads(1)
    warp.config.quiet=True
    warp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    tic=time.perf_counter()
    ev=judge.ev
    base=ROOT/"assets/go2"
    cfg,source=ev.inputs(base)
    models=policies(run,pairs)
    extract=judge.extractors()
    trials=[(dict(meta,panel=panel),actor) for panel in judge.PANELS for meta,actor in models]
    labels=[z["panel"] for z,_ in trials]
    check(sha(ROOT/"data/restart_cross/evaluation-repair.json")==
          "6f54073a651520e90e6a49d1e44e4cccdd36471e4edf911f78abf9ff85d96894","E12 settings")
    with patch.object(cmd_eval,"PLAN",ROOT/"data/restart_cross"),ev.physics(gpu,base,"fixed") as calls:
        matrices={k:schedule(k) for k in judge.PANELS}
        def tiled(matrix,n):
            check(n==len(labels),"panel layout")
            return {k:np.concatenate([matrices[label][k] for label in labels],axis=-1) for k in matrix}
        runner=wrap(ev.runner) if mode=="captured" else ev.runner
        with patch.object(ev,"tiled",tiled),patch.object(ev,"runner",runner):
            recorded=ev.rollout(cfg,trials,matrices["straight"])
        t.cuda.synchronize()
        done=time.perf_counter()
        def evaluate(i):
            meta=trials[i][0]
            label=meta["panel"]
            x,native,diag=extract[label](recorded,i,matrices[label],cfg)
            perf,_=judge.compact(x,native)
            hashes={k:hashlib.sha256(native[k]).hexdigest() for k in
                    ("qpos","qvel","ctrl","fz","torque","normalized_actor","warning")}
            row=dict(**meta,**diag,**perf,hashes=hashes)
            qualify_row(row)
            return row
        with ev.model_paths(gpu,base):
            if mode=="serial":
                rows=[evaluate(i) for i in range(72)]
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=CPU_WORKERS) as workers:
                    rows=list(workers.map(evaluate,range(72)))
        t.cuda.synchronize()
    stop=time.perf_counter()
    raw=out.with_name(out.stem+"-rows.json")
    write(raw,dict(rows=rows,source=source,matrix=judge.PANELS,calls=calls,worlds=27648,
                   physics_steps=27648*60000,mjwarp="4.0.0",steps=0,solver="fixed",mode=mode))
    panel=read(raw)
    reduced=api.reduce(panel)
    check({(r["seed"],r["update"]) for r in reduced}==set(pairs),"coverage")
    for r in reduced:
        score(r)
    write(out,dict(rows=reduced,raw=sha(raw),judge=api.PIN,mode=mode,program=sha(Path(__file__)),
                   loop_s=recorded[-1],before_scoring_s=done-tic,post_s=stop-done,
                   elapsed_s=time.perf_counter()-tic,physics_ms=.2,mjwarp="4.0.0",
                   peak_torch_bytes=t.cuda.max_memory_allocated()))
    print(mode,len(rows),sum(x["qualified"] for x in reduced),round(recorded[-1],2),round(stop-done,2),flush=True)


def compare(old,out,parent,step):
    expected={}
    for i in range(3):
        k=f"{parent}-e{step}-{i}"
        r=read(old/f"receipts/{k}.json")
        raw=old/f"eval/{k}-rows.json"
        check(r["plan"]==GPU and sha(raw)==r["raw"] and r["verified"],"prior judge")
        for x in read(raw)["rows"]:
            expected[x["seed"],x["panel"]]=signature(x)
    got=read(out)
    file=out.with_name(out.stem+"-rows.json")
    check(sha(file)==got["raw"],"raw binding")
    actual={(x["seed"],x["panel"]):signature(x) for x in read(file)["rows"]}
    check(len(expected)==72 and actual.keys()==expected.keys(),"panels")
    return [k for k in expected if expected[k]!=actual[k]]


def select(rows):
    check(len(rows)==6,"two blocks")
    groups={}
    for m in MODES:
        groups[m]=[rows[f"judge-{b}-{m}"]["process_s"] for b in (1,2)]
    check(all(r["matched"]==72 for r in rows.values()),"layout identity")
    faster=[k for k in MODES if all(x<.95*y for x,y in zip(groups[k],groups["serial"]))]
    return min(faster,key=lambda k:sum(groups[k])) if faster else "serial",groups


def measure(root,folder,job):
    import subprocess
    if job["kind"]=="select":
        method,cost=select({k:read(root/"receipts"/(k+".json")) for k in job["needs"]})
        return dict(eligible=True,selected=method,process_s=cost)
    old=root.parent/"long23"
    k=job["parent"]
    source=old/"receipts"/(k+".json")
    check(sha(source)==job["train"] and read(source)["plan"]==GPU,"weights")
    seeds=read(source)["job"]["seeds"]
    out=folder/"score.json"
    cmd=[sys.executable,"-B","-u",__file__,str(old/"train"/k),str(out),job["mode"],str(job["step"]),*map(str,seeds)]
    tic=time.perf_counter()
    subprocess.run(cmd,check=True)
    elapsed=time.perf_counter()-tic
    changed=compare(old,out,k,job["step"])
    summary=read(out)
    return dict(eligible=not changed,matched=72-len(changed),first=changed[:1],score=sha(out),process_s=elapsed,
                **{k:summary[k] for k in ("loop_s","post_s","before_scoring_s","peak_torch_bytes","raw")})


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0","scope")
    run,out,mode,u,*seeds=sys.argv[1:]
    process(Path(run),Path(out),[(int(s),int(u)) for s in seeds],mode)
