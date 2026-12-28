"""Native same-parent interventions. Isolate simulator version and score private choices on a common judge."""
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import sys
import time
import subprocess

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_history27 as h, rf_cpu_lane as lane, rf_review27 as review, rf_full27 as full
from tools.rf_pool import sha,read,check,write
from robofidelity import budget27 as budget

AGES=(320,384,448,192)
ARMS=("high","v42","periodic","random","fixed","priced","margin","reverse")
STEPS=64
PRIORITY=(2319033,2319044,2319042,2319029)
SEEDS=PRIORITY+tuple(s for s in h.TEST if s not in PRIORITY)
fp=h.old.fingerprint


def design():
    jobs={}
    for version in ("py40","py42"):
        jobs["build-"+version]=dict(kind="build",python=version)
    for age in AGES:
        for s in SEEDS:
            for order in h.ORDERS:
                group=[]
                for arm in (ARMS if not order else ARMS[::-1]):
                    version="py42" if arm=="v42" else "py40"
                    k=f"run-{age}-{s}-{order}-{arm}"
                    jobs[k]=dict(kind="run",age=age,seed=s,arm=arm,order=order,updates=STEPS,
                                 python=version,needs=["build-"+version])
                    group.append(k)
                jobs[f"pair-{age}-{s}-{order}"]=dict(kind="pair",needs=group)
        jobs[f"age-{age}"]=dict(kind="age",age=age,after=[k for k in jobs if k.startswith(f"pair-{age}-")])
    jobs["report"]=dict(kind="report",after=list(jobs))
    return {k:dict(v,cpu=True,python=v.get("python","py40")) for k,v in jobs.items()}


def jobs(root):
    out=design()
    ref=read(root.parent/"long23/receipts/b2-tile02.json")
    check(ref["verified"] and ref["plan"]==h.GPU,"verified tile parents")
    top=root.parent/"budget27"
    tab=full.earlier(top,"table")
    check(sha(top/"plan.json")==full.BUDGET and set(tab["data"])==set(map(str,budget.AGES)),"frozen table")
    for age,z in tab["data"].items():
        f=root.parent/f"history27/receipts/fit-{age}.json"
        check(sha(f)==z["source"] and read(f)["parents"]==list(h.TRAIN) and read(f)["model"]==z["model"]
              and not set(h.TRAIN)&set(SEEDS),"independent training set")
    digest=sha(top/"receipts/table.json")
    for age in AGES:
        for s in SEEDS:
            ph=ref["models"][str(s)]["ck"][str(age)]
            check(sha(h.checkpoint(root,s,age))==ph,"checkpoint")
            for order in h.ORDERS:
                for arm in ARMS:
                    out[f"run-{age}-{s}-{order}-{arm}"].update(parent=ph,table=digest)
    return out


def libs(root,version):
    return root/"runs"/("build-"+version)/"lib"


def bind(root,version):
    if version=="py40":
        original(libs(root,version))
    else:
        bind42(libs(root,version))
    check(lane.mj.__version__=={"py40":"4.0.0","py42":"4.2.0"}[version],"native version")


def bind42(lib):
    """Load the exact P08 fixture under 4.2 without using the 4.0-only replay module."""
    import numpy as np
    import os, ctypes, torch as t, mujoco as mj
    from p08 import v3_solver_test as fx
    from p06.support import Evidence
    from p06.train import draw,command
    from p07.objectives import Rewards,curvature
    from p03.cmd_common import observation,PHASE
    from torch import nn
    from torch.distributions import Normal
    from robofidelity import go2_fast
    check(os.getenv("CUDA_VISIBLE_DEVICES")=="-1" and mj.__version__=="4.2.0","native 4.2 only")
    t.set_num_threads(1)
    base=Path(os.environ["RF_FIXTURE_ROOT"])
    MODEL,_=fx.fixture_data(base,mj)
    with np.load(base/fx.TRAJECTORY,allow_pickle=False) as data:
        start=data["control"][0,1:38].copy().astype("f4")
    LIB=ctypes.CDLL(str(lane.build(lib)))
    LANE=ctypes.CDLL(str(go2_fast.build_lane(lib)))
    FEET=np.array([MODEL.geom(k).id for k in ("FL","FR","RL","RR")],np.int32)
    TRUNK,FLOOR=MODEL.body("trunk").id,MODEL.geom("floor").id
    Q0,V0=t.tensor(start[:19]),t.tensor(start[19:])
    SCALE=t.tensor([.18,.32,.4]*4)
    LO,HI=t.tensor(MODEL.actuator_ctrlrange.T,dtype=t.float32)
    JL,JH=t.tensor(MODEL.jnt_range[MODEL.actuator_trnid[:,0]].T,dtype=t.float32)
    SPEC=int(mj.mjtState.mjSTATE_INTEGRATION)
    WIDTH=mj.mj_stateSize(MODEL,SPEC)
    for name in ("np t mj Evidence draw command Rewards curvature observation PHASE nn Normal go2_fast "
                 "MODEL LIB LANE FEET TRUNK FLOOR Q0 V0 SCALE LO HI JL JH SPEC WIDTH").split():
        setattr(lane,name,locals()[name])


def choose(t,arm,x,table,age):
    model,cost,price=table[age]
    scores=h.ex.predict(x,model)[:,0]
    if arm in ("margin","reverse"):
        # Pre-solve speed error and incomplete stationary hold. Compare to reversing just this correction.
        delta=x[:,18].double().clamp(0,.5)*2+(1-x[:,0].double())*(1-x[:,12].double().clamp(0,1))
        z=(scores-scores.mean())/scores.std().clamp_min(1e-10)
        scores=z+(1 if arm=="margin" else -1)*delta
    mask,k,_=budget.allocate(scores[None],cost[None],price.reshape(1,1),"priced" if arm=="priced" else "fixed")
    check(int(k.item()) in budget.OPTIONS and int(mask.sum())==int(k.item()),"quota")
    return mask[0]


def advance(t,net,env,z,coin,hi,lo,arm,models,age):
    if arm in ("high","periodic","random","v42"):
        return h.advance(t,net,env,z,coin,hi,lo,"high" if arm=="v42" else arm,None,age)
    started=time.perf_counter()
    mask=choose(t,arm,h.h.first_action(net,env,lane,z[0],age),models,age)
    take=mask.numpy()
    sel=time.perf_counter()-started
    p=env.p
    p.count[:]=0
    act=p.act
    def request(_,ctrl,down):
        act(hi,ctrl,down,take)
        return act(lo,ctrl,down,~take)
    with patch.object(p,"act",request):
        data=lane.batch(env.rollout(net,z,hi))
    count=int(mask.sum())*32
    check(not p.warnings() and int(p.count[1])==100*count+20*(16384-count),"steps or warnings")
    return data,dict(rollout_s=time.perf_counter()-started,selection_s=sel,mask=fp(mask.expand(32,-1)),
                     high=count,substeps=int(p.count[1]),newton=int(p.count[0]))


def exam(root,folder):
    from robofidelity import strict
    bind(root,"py40")
    t=lane.t
    ids,commands=strict.commands(False,sets=2)
    out={}
    for file in sorted(folder.glob("actor-*.pt")):
        vec=t.load(file,weights_only=True,map_location="cpu")
        agent=lane.net(12)
        t.nn.utils.vector_to_parameters(vec,agent.parameters())
        score,plant=lane.drive(agent,ids,commands,lane.physics(.2,engine=True))
        check(score["out_of"]==60 and score["worlds"]==72 and not plant.warnings(),"judge")
        out[file.stem.split("-")[1]]=dict(score=score,actor=fp(vec),weight=sha(file))
    write(folder/"judged.json",out)


def run(root,folder,j):
    version=j["python"]
    lib=libs(root,version)
    build=read(root/f"receipts/build-{version}.json")
    check(build["files"]=={p.name:sha(p) for p in lib.glob("*.so")},"version-specific libraries")
    with patch.object(lane,"bind",lambda _: bind(root,version)):
        t,net,env,hi,lo=h.inputs(root,j)
    check(lane.mj.__version__==build["version"],"loaded version")
    path=root.parent/"budget27/receipts/table.json"
    check(sha(path)==j["table"],"unchanged table")
    models=budget.device_models({int(k):v for k,v in read(path)["data"].items()},"cpu")
    s,age,arm=j["seed"],j["age"],j["arm"]
    initial=dict(actor=fp(net.vector()),q=fp(env.q),v=fp(env.v),plan=fp(env.plan),parent=j["parent"])
    noise,coin,perm=[h.generator(t,s,age,i) for i in (0,1,2+j["order"])]
    progress=[]
    for i in range(j["updates"]):
        z=t.randn(32,512,12,generator=noise)
        ranks=t.rand(512,generator=coin)
        select_age=budget.age_key(age+i)
        data,cost=advance(t,net,env,z,ranks,hi,lo,arm,models,select_age)
        orders=lane.orders(perm,16384)
        lane.update(net,data,orders,512)
        check(all(int(net.opt.state[p]["step"])==(age+i+1)*32 and bool(t.isfinite(p).all()) for p in net.params),"Adam")
        row=dict(step=i+1,noise=fp(z),order=fp(t.stack(orders)),actor=fp(net.vector()),model_age=select_age,
                 falls=int(data["fall"].sum()),error=float(data["err"].mean()),reward=float(data["r"].mean()),**cost)
        if i==0:
            row["first"]={k:fp(v) for k,v in data.items()}
        progress.append(row)
        if i+1 in (32,j["updates"]):
            t.save(net.vector(),folder/f"actor-{i+1}.pt")
        if i%4==0:
            print(s,age,arm,i+1,row["reward"],flush=True)
    write(folder/"progress.json",progress)
    subprocess.run([str(root.parent/"next22/bin/py40"),"-B",__file__,str(root),str(folder)],check=True)
    result=read(folder/"judged.json")
    check(set(result)=={str(j["updates"]),*(["32"] if j["updates"]>=32 else [])}
          and all(z["actor"]==progress[int(k)-1]["actor"] for k,z in result.items()),"exam binding")
    return dict(eligible=True,initial=initial,progress=sha(folder/"progress.json"),panels=result,
                quotas=dict(Counter(x["high"]//32 for x in progress)),substeps=sum(x["substeps"] for x in progress))


original=lane.bind


def pair(root,job):
    arms={}
    common=set()
    for k in job["needs"]:
        r=read(root/f"receipts/{k}.json")
        j=r["job"]
        p=root/f"runs/{k}/progress.json"
        check(sha(p)==r["progress"],"trace")
        rows=read(p)
        common.add((j["age"],j["seed"],j["order"],tuple(sorted(r["initial"].items())),tuple((v["noise"],v["order"]) for v in rows)))
        arms[j["arm"]]=dict(steps=r["substeps"],first=rows[0]["first"],actor=rows[0]["actor"],
                   panels={t:[y["score"][m] for m in ("strict","fall","joint_limit")] for t,y in r["panels"].items()})
    check(len(common)==1 and set(arms)==set(ARMS),"parent, noise or permutation")
    check(len({arms[k]["steps"] for k in ("fixed","margin","reverse","periodic","random")})==1 and
          arms["high"]["steps"]==arms["v42"]["steps"],"equal work")
    fields=[k for k,v in arms["high"]["first"].items() if arms["v42"]["first"][k]!=v]
    return dict(eligible=True,arms=arms,changed_data=fields,changed_update=arms["high"]["actor"]!=arms["v42"]["actor"])


def aggregate(root,j):
    q={k:read(root/f"state/{k}.json")["state"] for k in j["after"]}
    missing=[k for k,s in q.items() if s!="done"]
    result=dict(eligible=not missing,missing=missing,counts=dict(Counter(q.values())))
    if missing:
        return result
    hsh=sha(root/"plan.json")
    rows={k:read(root/f"receipts/{k}.json") for k in q}
    check(all(v["plan"]==hsh and v["id"]==k for k,v in rows.items()),"source")
    if j["kind"]=="report":
        return dict(**result,ages={str(age):rows[f"age-{age}"]["contrasts"] for age in AGES})
    def values(arm,t,i):
        return [[sum(rows[f"pair-{j['age']}-{s}-{o}"]["arms"][arm]["panels"][t][i] for o in h.ORDERS)
                *50/(60 if i==0 else 72) for s in SEEDS]]
    stats={}
    for method,control in (("v42","high"),("fixed","random"),("priced","fixed"),("margin","fixed"),
                           ("margin","reverse"),("margin","periodic"),("margin","random"),("margin","high")):
        stats[method+"-vs-"+control]={t:[review.summary(values(control,t,i),values(method,t,i)) for i in range(3)] for t in ("32","64")}
    return dict(**result,contrasts=stats,columns=["strict_pp","falls_pp","limit_pp"])


def measure(root,folder,job):
    kind=job["kind"]
    if kind=="build":
        bind(root,job["python"])
        return dict(eligible=True,version=lane.mj.__version__,files={p.name:sha(p) for p in (folder/"lib").glob("*.so")})
    if kind=="run":
        return run(root,folder,job)
    if kind=="pair":
        return pair(root,job)
    result=aggregate(root,job)
    write(folder/"comparison.json",result)
    return result


if __name__=="__main__":
    exam(Path(sys.argv[1]),Path(sys.argv[2]))
