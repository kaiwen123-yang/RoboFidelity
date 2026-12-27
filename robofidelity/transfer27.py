"""Private, 32-action precision budgets for G1 and Franka. CPU classifiers are development tests."""
from __future__ import annotations
from contextlib import contextmanager
from functools import lru_cache
from itertools import combinations
from unittest.mock import patch
import time
from tools.rf_pool import check

WORLD,QUOTA,ROLL,MINI=16,4,32,128
AGES=(64,256,448)
ARMS=("periodic","stagger","random","mechanical","energy","exchange","reverse")
LEARNED=("energy","exchange","reverse")
STATE=("prev","age","episode","kick")


def age(u):
    return min(AGES,key=lambda n:abs(n-u))


@lru_cache(maxsize=8)
def subsets(n=WORLD,k=QUOTA):
    import numpy as np
    check(1<=k<n<=WORLD,"subset size")
    selected=list(combinations(range(n),k))
    mask=np.zeros((len(selected),n),dtype=float)
    mask[np.arange(len(mask))[:,None],np.array(selected)]=1
    mask.setflags(write=False)
    return mask


def objective(low,high,mini=MINI):
    """Expected sum of squared per-mini-batch score errors, with frozen advantage normalization."""
    import numpy as np
    lo,hi=(np.asarray(z,dtype=float) for z in (low,high))
    check(lo.shape==hi.shape and lo.ndim==3 and min(lo.shape)>0,"two contributions")
    ticks,n,_=lo.shape
    check(ticks*n%mini==0 and 1<=mini<=ticks*n and ticks*n>=2,"minibatches")
    rho=(mini-1)/(ticks*n-1)
    square=lambda x:np.einsum("tnd,tnd->n",x,x)
    a=lo.sum((0,1))
    delta=(hi-lo).sum(0)
    constant=(1-rho)*square(lo).sum()+rho*(a@a)
    linear=(1-rho)*(square(hi)-square(lo))+2*rho*(delta@a)
    quad=rho*delta@delta.T
    personal=(1-rho)*(square(lo)-square(hi))+rho*((lo.sum(0)**2-hi.sum(0)**2).sum(1))
    check(np.isfinite(constant) and all(np.isfinite(z).all() for z in (linear,quad,personal)), "finite proxy")
    return constant,linear,quad,personal


def evaluate(masks,constant,linear,quad):
    import numpy as np
    return constant+masks@linear+np.einsum("ni,ni->n",masks@quad,masks)


def label(low,high,quota=QUOTA,mini=MINI):
    import numpy as np
    c,v,q,personal=objective(low,high,mini)
    n=len(v)
    masks=subsets(n,quota)
    cost=evaluate(masks,c,v,q)
    avg=cost.mean()
    check(np.isfinite(cost).all() and cost.min()>=-1e-8*max(c,avg,1.), "invalid proxy loss")
    inc=cost@masks/masks.sum(0)
    exc=cost@(1-masks)/(1-masks).sum(0)
    gain=exc-inc
    scale=max(avg/n,1e-12)
    check(abs(gain.sum())<1.e-7*max(avg,1.),"balanced contrast")
    y=np.column_stack((personal,gain))/scale
    return y,c,v,q,cost


def prediction_input(robot,obs,raw):
    """Only an actor observation and its sampled current action. No simulator hidden commands."""
    import numpy as np
    check(robot in ("g1","panda") and obs.shape[0]==len(raw)==WORLD,"inputs")
    x=obs.detach().double().numpy()
    cmd=raw.detach().tanh().double().numpy()
    check(np.isfinite(x).all() and np.isfinite(cmd).all() and not x[:,-2:].any(),"hidden perturbation")
    nq=36 if robot=="g1" else 16
    q=x[:,:nq]/4
    v=x[:,nq:nq+(35 if robot=="g1" else 15)]*4
    norm=lambda z:np.sqrt((z*z).sum(1))
    if robot=="g1":
        risk=norm(q[:,:2])/.2+norm(v[:,:2])/.5+norm(q[:,4:6])/.17+norm(v[:,3:5])/2.
        extra=(q[:,2],norm(q[:,:2]),norm(v[:,:2]),norm(q[:,4:6]),norm(v[:,3:5]))
    else:
        risk=norm(q[:,9:11])/.03+norm(v[:,9:11])/.25+abs(q[:,7]+q[:,8])/.04
        extra=(q[:,11],norm(q[:,9:11]),norm(v[:,9:11]),abs(q[:,7]+q[:,8]),abs(v[:,11]))
    features=np.column_stack((x,cmd,risk,*extra,norm(cmd)))
    return features,risk


def fit(x,y,penalty=.03):
    import numpy as np
    check(x.ndim==2 and y.shape==(len(x),2) and penalty>0 and
          np.isfinite(x).all() and np.isfinite(y).all(),"fit rows")
    mean=x.mean(0)
    std=x.std(0).clip(1e-5)
    z=((x-mean)/std).clip(-4,4)
    design=np.column_stack((z,z*z))
    bias=design.mean(0)
    design-=bias
    weights=np.linalg.solve(design.T@design/len(x)+np.eye(design.shape[1])*penalty,design.T@y/len(x))
    check(np.isfinite(weights).all(),"fit")
    return dict(mean=mean,std=std,bias=bias,weights=weights)


def predict(fit,x):
    import numpy as np
    z=((x-fit["mean"])/fit["std"]).clip(-4,4)
    pred=(np.column_stack((z,z*z))-fit["bias"])@fit["weights"]
    check(pred.shape==(WORLD,2) and np.isfinite(pred).all(),"scores")
    return pred


def choose(arm,robot,seed,u,obs,raw,model=None):
    import numpy as np
    check(arm in ARMS,"method")
    ticks=np.arange(ROLL)[:,None]
    slots=np.arange(WORLD)[None,:]
    if arm in ("periodic","stagger"):
        mask=(ticks+(0 if arm=="periodic" else slots))%4==0
        return np.broadcast_to(mask,(ROLL,WORLD)).copy()
    if arm=="random":
        scores=np.random.default_rng(29000000000+seed*1024+u).random(WORLD)
    else:
        x,scores=prediction_input(robot,obs,raw)
        if arm in LEARNED:
            scores=predict(model,x)[:,0 if arm=="energy" else 1]
            if arm=="reverse":
                scores=-scores
    mask=np.zeros(WORLD,dtype=bool)
    mask[np.argsort(-scores,kind="stable")[:QUOTA]]=True
    return np.tile(mask,(ROLL,1))


def start(lib,robot,seed):
    env=lib.Native(robot,WORLD,1)
    pool=lib.Cohort(env,1,WORLD,"cpu")
    return pool,pool.admit(0,seed)


def snapshot(lib,learner):
    import numpy as np
    task=learner.task
    env=task.plant
    spec=lib.mj.mjtState.mjSTATE_INTEGRATION
    z=np.empty((WORLD,lib.mj.mj_stateSize(env.m,spec)))
    for j,d in enumerate(env.d):
        lib.mj.mj_getState(env.m,d,z[j],spec)
    check(not learner.window,"not at update boundary")
    return (z,{k:getattr(task,k).clone() for k in STATE},env.q.clone(),env.v.clone(),
            learner.random.get_state().clone())


def restore(lib,learner,memory):
    task=learner.task
    env=task.plant
    z,clock,q,v,rng=memory
    for j,d in enumerate(env.d):
        lib.mj.mj_resetData(env.m,d)
        lib.mj.mj_setState(env.m,d,z[j],lib.mj.mjtState.mjSTATE_INTEGRATION)
    for k,value in clock.items():
        getattr(task,k).copy_(value)
    env.q.copy_(q)
    env.v.copy_(v)
    learner.random.set_state(rng)
    check(not learner.window,"window must be empty")


@contextmanager
def dispatch(lib,l,arm,models=None):
    """One physical state per world. Change only the integration interval, restoring it on exit."""
    import numpy as np
    t=lib.t
    task=l.task
    env=task.plant
    check(env.n==WORLD and env.ms==1 and lib.ROLL==ROLL and abs(env.m.opt.timestep-.001)<1e-12,
          "native environment")
    check(arm in ARMS or arm in (10,20,40,80),"route")
    book=dict(windows=[],fine=0,steps=0,actions=0,rank_s=0.,physics_s=0.)
    plan=None
    dt0=env.m.opt.timestep
    def step(u,force):
        nonlocal plan
        tick=book["actions"]//WORLD%ROLL
        if tick==0:
            check(len(l.window)==1,"first sample before solve")
            tic=time.perf_counter()
            if arm in ARMS:
                obs,raw=l.window[0][:2]
                key=age(l.update)
                mask=choose(arm,task.robot,task.seed,l.update,obs,raw,
                            models[key] if arm in LEARNED else None)
                check(mask.shape==(ROLL,WORLD) and mask.sum()==QUOTA*ROLL,"fixed cost")
                plan=np.where(mask,20,10)
            else:
                plan=np.full((ROLL,WORLD),arm,dtype=int)
            book["rank_s"]+=time.perf_counter()-tic
            book["windows"].append(np.packbits(plan==20,bitorder="little").tobytes().hex())
        start_time=time.perf_counter()
        controls,applied=u.numpy(),force.numpy()
        for i,d in enumerate(env.d):
            steps=int(plan[tick,i])
            env.m.opt.timestep=.02/steps
            d.ctrl[:]=controls[i]
            if task.robot=="g1":
                d.xfrc_applied[1,:2]=applied[i]
            lib.mj.mj_step(env.m,d,nstep=steps)
            check(not any(w.number for w in d.warning),"native warning")
        env.m.opt.timestep=dt0
        env.q.copy_(t.from_numpy(np.stack([d.qpos for d in env.d])))
        env.v.copy_(t.from_numpy(np.stack([d.qvel for d in env.d])))
        book["physics_s"]+=time.perf_counter()-start_time
        book["actions"]+=WORLD
        book["steps"]+=int(plan[tick].sum())
        book["fine"]+=int((plan[tick]==20).sum())
    try:
        with patch.object(env,"step",step):
            yield book
        check(book["actions"]==ROLL*WORLD*len(book["windows"]),"rollout alignment")
        if arm in ARMS:
            check(book["actions"]==4*book["fine"] and book["steps"]*2==25*book["actions"],"cost")
    finally:
        env.m.opt.timestep=dt0
def window(lib,l):
    """Frozen policy, identical GAE recurrence to the actor update, before mini-batching."""
    t=lib.t
    check(len(l.window)==ROLL,"horizon")
    with t.no_grad():
        x,a,_,v,r,done,term,boot=map(t.stack,zip(*l.window))
        l.window.clear()
        adv=t.empty_like(r)
        z=t.zeros_like(r[0])
        for i in reversed(range(ROLL)):
            z=r[i]+.99*boot[i]*(~term[i])-v[i]+.99*.95*z*(~done[i])
            adv[i]=z
        # Preserve the same observation batch size used at action sampling.
        mean=t.stack([l.actor(s) for s in x])
        hidden=t.stack([l.actor[:-1](s) for s in x])
        hidden=t.cat((hidden,t.ones_like(adv[...,None])),dim=-1)
        check(all(bool(t.isfinite(a).all()) for a in (x,r,adv,hidden,mean)),"frozen values")
        return dict(obs=x,raw=a,score=(a-mean)/(.4**2),basis=hidden,adv=adv,reward=r,term=term)


def branch(lib,pool,l,steps,models=None):
    with dispatch(lib,l,steps,models) as estimate,patch.object(l,"learn",lambda:window(lib,l)):
        recorded=pool.advance()[l.task.seed]
    return recorded,estimate


def label_window(lib,pool,l,probe=False,sensitivity=False):
    import numpy as np
    t=lib.t
    before=snapshot(lib,l)
    records={}
    meter={}
    choices=([80] if sensitivity else [])+([40,10,"random",20] if probe else [40,10,20])
    for steps in choices:
        restore(lib,l,before)
        row,stats=branch(lib,pool,l,steps)
        records[steps]=row
        meter[str(steps)]=stats["steps"]
    ref=records[40]
    for row in records.values():
        check(all(t.equal(ref[k][0],row[k][0]) for k in ("obs","raw","basis","score")),
              "current action cannot signal future physics")
    if probe:
        # Check per-world splicing under a real mixed native integration, including any asynchronous resets.
        mask=choose("random",l.task.robot,l.task.seed,l.update,None,None)[0]
        for k,x in records["random"].items():
            cond=t.as_tensor(mask).view(1,WORLD,*([1]*(x.ndim-2)))
            check(t.equal(t.where(cond,records[20][k],records[10][k]),x),"mixture changed "+k)
    x,risk=prediction_input(l.task.robot,ref["obs"][0],ref["raw"][0])
    def contribution(seq,center,scale):
        advantage=(seq["adv"].double()-center)/scale
        a=advantage[...,None]*seq["score"].double()
        return (a[...,None]*seq["basis"].double()[:,:,None,:]).flatten(2).numpy()
    def compute(which):
        mu=records[which]["adv"].double().mean()
        scale=records[which]["adv"].double().std()+1e-8
        oracle=contribution(records[which],mu,scale)
        return label(contribution(records[10],mu,scale)-oracle,contribution(records[20],mu,scale)-oracle)
    y,c,v,q,cost=compute(40)
    changes=None
    if sensitivity:
        alt,_,_,_,cost_alt=compute(80)
        def top(a):
            return set(np.argsort(-a[:,1],kind="stable")[:QUOTA].tolist())
        def regret(a,b):
            return float((b[a.argmin()]-b.min())/max(b.mean(),1e-12))
        changes=dict(same_sign=(np.sign(y)==np.sign(alt)).sum(0).tolist(),
                     top_common=len(top(y)&top(alt)),
                     minimizers_common=int((subsets()[cost.argmin()]*subsets()[cost_alt.argmin()]).sum()),
                     loss_at_025=regret(cost,cost_alt),loss_at_050=regret(cost_alt,cost))
    check(np.isfinite(y).all() and x.shape[0]==WORLD,"training labels")
    losses={str(s):dict(terminal=int(row["term"].sum()),reward=float(row["reward"].mean()))
            for s,row in records.items()}
    return dict(x=x,risk=risk,y=y,constant=c,linear=v,quad=q),dict(work=meter,branches=losses,
               min=float(cost.min()),mean=float(cost.mean()),max=float(cost.max()),
               negative_personal=int((y[:,0]<0).sum()),contrast_sum=float(y[:,1].sum()),reference_check=changes)


def load_learner(lib,l,z):
    check(z["robot"]==l.task.robot and z["seed"]==l.task.seed and z["initial"]==l.initial,"parent actor")
    l.actor.load_state_dict(z["actor"])
    l.critic.load_state_dict(z["critic"])
    l.opt.load_state_dict(z["adam"])
    l.random.set_state(z["rng"])
    l.update=z["update"]
    check(all(int(s["step"])==l.update*12 for s in z["adam"]["state"].values()),"parent Adam")
    check(lib.digest(l.snapshot())==lib.digest(z),"copy identity")


def evaluate_panel(lib,robot,actor,panel,task):
    """Record physical failure times without changing the original evaluator or its decisions."""
    t=lib.t
    data={}
    class Visible(task):
        def starts(self,mask):
            q,v=super().starts(mask)
            check(not data and len(mask)==48 and bool(mask.all()),"single panel initialization")
            strength=(self.kick.square().sum(1).sqrt() if robot=="g1"
                      else 1000*(q[:,9:11]-self.home[9:11]).abs().amax(1))
            data.update(strength=strength.tolist(),first=t.full((48,),-1,dtype=t.long))
            return q,v
        def feedback(self):
            row=super().feedback()
            hit=(data["first"]<0)&row[1]
            data["first"][hit]=self.age[hit]-1
            return row
    with patch.object(lib,"Task",Visible):
        z=lib.evaluate(robot,actor,panel,n=48)
    first=data["first"]
    check(int((first>=0).sum())==z["unsafe"] and sum(v>=10 for v in z["hold"])==z["success"],
          "observational judge")
    return dict(result=z,strength=data["strength"],failed_at=first.tolist())
