"""Real CPU PPO, signed independent development scores and replay for fixed 128-world requests."""
from __future__ import annotations

import hashlib
import math
from types import SimpleNamespace
from unittest.mock import patch
from tools import rf_cause28 as c, rf_grip27 as grip, rf_cpu_lane as lane
from tools.rf_pool import check,read,sha
from robofidelity import seat28 as seat

HAND_TEST=(2812821,2812822)
GO_TEST=((13,29,1),(30,5,17))


def stamp(x):
    """Hash arrays and tensors as typed leaves; no pickle-dependent byte order."""
    import numpy as np
    h=hashlib.sha256()
    def walk(z):
        if isinstance(z,(tuple,list)):
            h.update(str(len(z)).encode())
            for v in z:
                walk(v)
        elif isinstance(z,dict):
            for k in sorted(z):
                h.update(repr(k).encode())
                walk(z[k])
        elif hasattr(z,"detach") or isinstance(z,np.ndarray):
            a=z.detach().contiguous().numpy() if hasattr(z,"detach") else z
            h.update(str((a.dtype,a.shape)).encode())
            h.update(a.tobytes())
        else:
            h.update(repr(z).encode())
    walk(x)
    return h.hexdigest()


def start(root,j):
    import torch as t
    t.set_num_threads(1)
    go=j["robot"]=="go"
    if go:
        lib=c.libs(root,"py40")
        source=read(root/"receipts/build-py40.json")
        check(source["files"]=={p.name:sha(p) for p in lib.glob("*.so")},"library digest")
        with patch.object(lane,"bind",lambda _:c.bind(root,"py40")):
            _,agent,env,hi,lo=c.h.inputs(root,j)
        age=c.budget.age_key(j["age"])
        fitfile=root.parent/f"history27/receipts/fit-{age}.json"
        check(j["prior"]==sha(fitfile),"Go2 model")
        model,_=c.h.trained(root.parent/"history27",age)
        sim=hand=None
    else:
        hand,agent,sim,env=grip.start(root,j)
        hi=lo=None
        key=f"fit-{j['age']}-{j['group']}"
        check(sha(root.parent/f"grip27/receipts/{key}.json")==j["prior"] and
              sim.mj.__version__=="4.2.0","LEAP model")
        model=grip.fitted(root.parent/"grip27",dict(j,needs=[key]))
    check(env.n==seat.WIDTH[j["robot"]],"physical width")
    return SimpleNamespace(t=t,go=go,net=agent,env=env,hi=hi,lo=lo,sim=sim,hand=hand,model=model)


def snapshot(s):
    if s.go:
        return s.env.snapshot()
    state,scene,plant=s.sim.take(s.env)
    return s.t.from_numpy(state.copy()),scene,plant


def restore(s,z):
    if s.go:
        s.env.restore(z)
    else:
        s.sim.restore(s.env,(z[0].numpy(),z[1],z[2]))


def learner(s):
    return stamp(([p for p in s.net.params],s.net.opt.state_dict()))


def stream(j,field,u):
    # The same first-action draw is shared even across the two independent future suffixes.
    # Orders vary independently of the rollout noise. No arm ID enters any common draw.
    phase=j["phase"]
    suffix=j.get("future",0)
    if field=="order":
        suffix=j.get("order",0)
    if u==0 and field in ("first","roster"):
        suffix=0
    return seat.key(j["robot"],j["age"],j["seed"],phase,field,u,suffix)


def observe(s,j,u):
    t=s.t
    shape=(s.env.n,12 if s.go else 16)
    draw=t.Generator().manual_seed(stream(j,"noise",u))
    z=t.stack([t.randn(shape,generator=draw) for _ in range(32)])
    if u==0:
        first=t.Generator().manual_seed(stream(j,"first",u))
        z[0]=t.randn(shape,generator=first)
    if s.go:
        age=c.budget.age_key(j["age"])
        x=c.h.h.first_action(s.net,s.env,lane,z[0],age)
        prior=c.h.ex.predict(x,s.model)[:,0]
        event=c.h.value26.rank(x,"event")
    else:
        x=grip.g.features(s.net,s.env,z[0])
        prior=grip.g.rank(x,s.model)[:,1]
        event=grip.g.simple(x,"physical")
    inputs=dict(x=seat.private_features(j["robot"],x.numpy()),prior=prior.numpy(),event=event.numpy())
    return inputs,z


def collect(s,z,mask):
    import numpy as np
    t=s.t
    n=s.env.n
    seat.validate(mask,n)
    if s.go:
        p=s.env.p
        p.count[:]=0
        act=p.act
        i=0
        def request(_,ctrl,down):
            nonlocal i
            take=mask[i]
            i+=1
            act(s.hi,ctrl,down,take)
            return act(s.lo,ctrl,down,~take)
        with patch.object(p,"act",request):
            data=lane.batch(s.env.rollout(s.net,z,s.hi))
        check(i==32 and int(p.count[1])==seat.steps("go") and not p.warnings(),"native Go2 steps")
        return data
    # Feed the explicitly paired first noise draw without changing the frozen agent or its loss.
    randn=t.randn
    count=0
    def draw(*shape,**kw):
        nonlocal count
        if kw.get("generator") is not s.net.gen:
            return randn(*shape,**kw)
        check(shape==((n,16),) and count<32,"action noise")
        count+=1
        return z[count-1]
    codes=np.where(mask,2,5).astype(np.int32)
    with s.sim.run(codes) as calls, patch.object(t,"randn",draw):
        data=s.net.collect(s.env)
    check(count==32 and calls[2]==32*seat.K and calls[5]==32*(n-seat.K) and
          calls[1]==0 and sum(num*(50//code) for code,num in calls.items())==seat.steps("hand"),
          "native LEAP steps")
    return data


def update(s,j,u,data):
    t=s.t
    gen=t.Generator().manual_seed(stream(j,"order",u))
    if s.go:
        orders=lane.orders(gen,16384)
        lane.update(s.net,data,orders,512)
        clock=32
    else:
        # Capture actual private permutations, not just their seeds.
        orders=[]
        fn=t.randperm
        def draw(*a,**kw):
            v=fn(*a,**kw)
            if kw.get("generator") is s.net.gen:
                orders.append(v)
            return v
        s.net.gen.set_state(gen.get_state())
        with patch.object(t,"randperm",draw):
            s.net.update(data)
        clock=16
    check(len(orders)==4 and all(len(x)==s.env.n*32 for x in orders),"four epochs")
    check(all(int(s.net.opt.state[p]["step"])==(j["age"]+u+1)*clock and
              bool(t.isfinite(p).all()) for p in s.net.params),"private optimizer")
    return stamp(orders)


def save_actor(s,file):
    actor=s.net.actor.state_dict()
    s.t.save(actor,file)
    return stamp(actor)


def hand_detail(panels,scores):
    """Overlapping error counts. Qualification still comes from the frozen spin judge."""
    check(len(scores)==len(panels)==2,"two hand panels")
    for scene,r in zip(panels,scores,strict=True):
        check(scene==r["scenario"],"hand scene identity")
        grip.baseline.validate_panel(r)
    errors=[(angle<math.pi,hold<10,changes<2) for r in scores
            for angle,hold,changes in zip(*(r["per_case"][k] for k in
                                            ("support_yaw","hold","tip_changes")),strict=True)]
    return dict(panels=panels,raw=scores,below_angle=sum(a for a,b,c in errors),
                short_hold=sum(b for a,b,c in errors),few_changes=sum(c for a,b,c in errors))


def judge(s,file,validation):
    """Reload only this policy and drive independent fixed-fidelity scenes."""
    t=s.t
    state=t.load(file,map_location="cpu",weights_only=True)
    if s.go:
        from robofidelity import strict
        actor=lane.net(12)
        actor.load_state_dict(state)
        offsets=GO_TEST if validation else strict.OFFSETS[:2]
        check(set(GO_TEST).isdisjoint(strict.OFFSETS[:2]),"case split")
        with patch.object(strict,"OFFSETS",offsets):
            ids,cmd=strict.commands(False,sets=2)
        r,plant=lane.drive(actor.eval(),ids,cmd,lane.physics(.2,engine=True))
        check((r["out_of"],r["worlds"])==(60,72) and not plant.warnings() and
              int(r["mask"],16).bit_count()==r["strict"],"common Go2 judge")
        values=[r["strict"],r["fall"],r["joint_limit"]]
        detail=dict(offsets=offsets,raw=r)
    else:
        from tools.rf_dex26 import evaluate
        actor=s.hand.Agent(t.device("cpu"),0).actor
        actor.load_state_dict(state)
        panels=HAND_TEST if validation else grip.baseline.PANELS
        check(set(HAND_TEST).isdisjoint(grip.baseline.PANELS),"case split")
        scores=[evaluate("spin",actor.eval(),k,32,dt=1.)[0] for k in panels]
        for r in scores:
            r.pop("seconds")
        values=[sum(r[k] for r in scores) for k in ("success","drop","limit")]
        detail=hand_detail(panels,scores)
    return dict(values=values,actor=stamp(actor.state_dict()),detail=detail)
