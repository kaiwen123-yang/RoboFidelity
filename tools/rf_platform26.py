"""Per-robot development cohorts. Native simulation only, no GPU performance claims."""
from pathlib import Path
from unittest.mock import patch
import json
import time
from tools.rf_pool import check,read,write,sha

AGENTS=("g1","panda")
POINTS=(64,256,448,512)
SEEDS=tuple(range(2651001,2651013))
EVAL=(2658101,2658102)
LOADS=(0,65,125,165)
CANDIDATES={"old":(0.,0.,False),"static":(0.,0.,True),
            "ankle":(8.,1.5,False),"combined":(8.,1.5,True)}
DT=(.25,.5,1.,2.,5.,10.)


def jobs(root):
    d={}
    for load in LOADS:
        for label in CANDIDATES:
            d[f"g1-{label}-{load}"]=dict(kind="support",cpu=True,load=load,law=label,
                                       panels=[2658103,2658104])
    for mode in ("home","open","flex"):
        for dt in DT:
            d[f"hand-{mode}-{int(100*dt)}"]=dict(kind="hold",cpu=True,mode=mode,dt=dt,
                                               seeds=list(range(2657001,2657033)))
    for seed in SEEDS:
        for ms in ((1,2) if seed%2 else (2,1)):
            for robot in AGENTS:
                d[f"{robot}-ppo-{ms}-{seed}"]=dict(kind="ppo",cpu=True,robot=robot,ms=ms,seed=seed,
                    points=list(POINTS),worlds=16,panels=list(EVAL),
                    needs=["g1-combined-0","g1-combined-125"] if robot=="g1" else [])
    return d


def assess(lib,robot,actor,panel):
    return lib.evaluate(robot,actor,panel,n=48)


def support(job):
    from robofidelity.platform26 import residual
    from robofidelity import cross22 as lib
    lib.t.set_num_threads(1)
    law=residual(*CANDIDATES[job["law"]],load=job["load"])
    tab=[]
    with patch.object(lib,"Task",law):
        for seed in job["panels"]:
            tab.append(assess(lib,"g1",None,seed))
    ok=job["law"]!="combined" or job["load"]!=0 or (sum(r["success"] for r in tab)>=90
        and not any(r["unsafe"] for r in tab))
    return dict(eligible=ok,profiles=tab,method=CANDIDATES[job["law"]],
                scope="Development feedback control without a learned residual. Gate only on the no-push combined test.")


def hold(job,folder):
    from robofidelity.platform26 import holding_case
    import numpy as np
    table=[]
    histories=[]
    for seed in job["seeds"]:
        row=holding_case(job["dt"],seed,job["mode"])
        histories.append(row.pop("trace"))
        table.append(row)
    file=folder/"motion.npz"
    np.savez_compressed(file,records=np.array(histories,dtype=np.float64),seed=np.array(job["seeds"]))
    return dict(eligible=True,cases=table,sha256=sha(file),
                columns=["tick10ms","x","y","z","qw","qx","qy","qz","dist","cube_contacts",
                         "tips","inter_finger","ncon","nefc","iterations_first_island","worst_limit_rad"],
                scope="Two seconds at fixed commands and common perturbations, diagnostic CPU timing only.")


def learn(job,folder):
    from robofidelity.platform26 import residual
    from robofidelity import cross22 as lib
    t=lib.t
    t.set_num_threads(1)
    robot,seed,ms,n=(job[k] for k in ("robot","seed","ms","worlds"))
    tic=time.perf_counter()
    with patch.object(lib,"Task",residual()):
        env=lib.Native(robot,n,ms)
        pool=lib.Cohort(env,1,n,"cpu")
        learner=pool.admit(0,seed)
        z=dict(initial=learner.initial,model=lib.SIZES[robot],obs=learner.task.dimension,
               mujoco=lib.mj.__version__,torch=str(t.__version__),updates=max(job["points"]),
               clocks={},scores={},checkpoints={},decisions=n*lib.ROLL*max(job["points"]))
        def evaluate(actor):
            return [assess(lib,robot,actor,panel) for panel in job["panels"]]
        z["zero"]=evaluate(None)
        z["initial_eval"]=evaluate(learner.actor)
        log=folder/"progress.jsonl"
        with log.open("x") as f:
            for u in range(1,max(job["points"])+1):
                row=pool.advance()[seed]
                check(row["update"]==u,"rollout clock")
                print(json.dumps(row,allow_nan=False),file=f,flush=True)
                if u in job["points"]:
                    payload=learner.snapshot()
                    check(all(int(r["step"])==12*u for r in payload["adam"]["state"].values()),"Adam clock")
                    path=folder/f"u{u}.pt"
                    t.save(payload,path)
                    ck=t.load(path,map_location="cpu",weights_only=True)
                    check(lib.digest(payload)==lib.digest(ck),"restored learner")
                    actor,_=lib.network(learner.task.dimension,env.m.nu,"cpu",seed)
                    actor.load_state_dict(ck["actor"])
                    z["checkpoints"][u]=dict(sha256=sha(path),identity=lib.digest(ck))
                    z["scores"][u]=evaluate(actor.eval())
                    z["clocks"][u]=time.perf_counter()-tic
                    print(seed,u,sum(r["success"] for r in z["scores"][u]),flush=True)
        z["progress"]=sha(log)
        z["eligible"]=True
        z["scope"]="CPU training on new controls, native 1 ms validation, no GPU or Go2 threshold."
        return z


def measure(root,folder,job):
    if job["kind"]=="support":
        return support(job)
    if job["kind"]=="hold":
        return hold(job,folder)
    check(job["kind"]=="ppo","stage")
    return learn(job,folder)
