"""Cross-robot independent CPU PPO development baseline and held-out assessment."""
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.rf_pool import read,sha,write,check

SEEDS=tuple(range(1873101,1873109))
UPDATES=128
WORLDS=16
POINTS=(32,64,128)
ASSESS=1879901
TEST_WORLDS=24


def specs():
    return {f"{robot}-{ms}-{seed}":dict(robot=robot,ms=ms,seed=seed,updates=UPDATES,worlds=WORLDS)
            for seed in SEEDS for ms in ((2,1) if seed%2 else (1,2)) for robot in ("g1","panda")}


def plan(root):
    tasks=[]
    for key in specs():
        tasks.append(dict(id=key,lane="cpu",asks=key,stage="native",tries=1,cores=1,
            run=["{root}/../next22/bin/py42","-B","-u","{repo}/tools/rf_cross_train.py","train","{root}",key],
            done=f"results/{key}.json",ok=[["finished","==",True]]))
    pins=["tools/rf_cross_train.py","robofidelity/cross22.py","tools/rf_pool.py",
          "tools/rf_lanes.py","data/cross22/models/manifest.json"]
    return dict(schema="rf.lanes.v1",repo=str(ROOT),root=str(root),
        pins={k:sha(ROOT/k) for k in pins},deadline=None,isolated_logs=True,strict_edges=True,
        env=dict(CODEX_HOOK="0",CUDA_VISIBLE_DEVICES="-1"),capacity=dict(cpu=4,cores=4,gpu=0,judge=0),
        tasks=tasks,experiments=specs(),assessment=dict(cases=TEST_WORLDS,ms=1,points=list(POINTS),seed=ASSESS),
        scope="Simulated controls, CPU PPO. No GPU speed or formal qualification credit.")


def train(root,key):
    from robofidelity import cross22 as lib
    t=lib.t
    t.set_num_threads(1)
    conf=read(root/"cpu.json")
    check(conf==plan(root),"source or task change")
    cfg=conf["experiments"][key]
    robot,ms,seed=cfg["robot"],cfg["ms"],cfg["seed"]
    folder=root/"run"/key
    folder.mkdir(parents=True,exist_ok=False)
    then=time.monotonic()
    env=lib.Native(robot,WORLDS,ms)
    pool=lib.Cohort(env,1,WORLDS,"cpu")
    learner=pool.admit(0,seed)
    z=dict(robot=robot,ms=ms,seed=seed,initial=learner.initial,model=list(lib.SIZES[robot]),
           program=sha(Path(__file__)),plan=sha(root/"cpu.json"),versions=[lib.mj.__version__,str(t.__version__)],
           observation=learner.task.dimension,scores={},checkpoints={},finished=False)
    write(folder/"start.json",z)
    base=time.monotonic()
    z["zero"]=lib.evaluate(robot,None,ASSESS,TEST_WORLDS)
    z["initial_eval"]=lib.evaluate(robot,learner.actor,ASSESS,TEST_WORLDS)
    eval_s=time.monotonic()-base
    with (folder/"progress.jsonl").open("x") as log:
        for step in range(1,UPDATES+1):
            row=pool.advance()[seed]
            check(row["update"]==step,"clock")
            if step in POINTS:
                payload=learner.snapshot()
                check(all(int(x["step"])==12*step for x in payload["adam"]["state"].values()),"Adam")
                file=folder/f"u{step}.pt"
                t.save(payload,file)
                loaded=t.load(file,map_location="cpu",weights_only=True)
                check(lib.digest(payload)==lib.digest(loaded),"persistence")
                z["checkpoints"][step]=dict(sha256=sha(file),logical=lib.digest(loaded))
                tic=time.monotonic()
                actor,_=lib.network(learner.task.dimension,env.m.nu,"cpu",seed)
                actor.load_state_dict(loaded["actor"])
                z["scores"][step]=lib.evaluate(robot,actor.eval(),ASSESS,TEST_WORLDS)
                eval_s+=time.monotonic()-tic
            row.update(elapsed=time.monotonic()-then)
            print(json.dumps(row,allow_nan=False),file=log,flush=True)
            if step%8==0:print(key,step,round(row["elapsed"],2),flush=True)
    z.update(finished=True,wall_s=time.monotonic()-then,eval_s=eval_s,
             decisions=WORLDS*UPDATES*lib.ROLL,substeps=WORLDS*UPDATES*lib.ROLL*env.sub,
             progress=sha(folder/"progress.jsonl"))
    write(root/"results"/(key+".json"),z)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU only")
    mode,folder,*args=sys.argv[1:]
    root=Path(folder).resolve()
    if mode=="build":
        f=root/"cpu.json"
        if f.exists():check(read(f)==plan(root),"registration changed")
        else:write(f,plan(root))
        print("cpu",sha(f),len(specs()))
    elif mode=="train":train(root,*args)
    else:raise ValueError(mode)
