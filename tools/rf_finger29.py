"""LEAP spin selection using only measured pre-action support and motion."""
from pathlib import Path
from unittest.mock import patch
import math
import time

from tools import rf_seat28 as study,rf_review27 as review
from tools.rf_pool import check,read,write,sha

sim=study.sim
rule=study.rule
ARMS=("random","motion","slow","fast","slow16","fast16")
AGES=(384,448)
DRAWS=((0,0),(1,1))
PANELS=(2912931,2912932)
PRIOR="f047e34145a3dc6f4905ecb73ad4d8a21845de3cfbd8b586cddb451f9bcf48f8"


def design():
    p={"source":study.node("hand","source",hold=["../seatleap28/lanes-complete.json#plan","==",PRIOR])}
    for age in AGES:
        pairs=[]
        for i,s in enumerate(study.HAND):
            state=study.prepare(p,"hand",s,age,2,"source")
            p[state]["phase"]="turn-warm"
            for f,o in DRAWS:
                order=ARMS if (i+f)%2==0 else ARMS[::-1]
                pairs.append(study.group(p,"hand",state,"turn",f,o,order,32,(16,32)))
        p[f"turn-{age}"]=study.node("hand","age",age=age,after=pairs)
    p["report"]=study.node("hand","summary",after=list(p))
    return p


def jobs(root):
    check(sha(root.parent/"seatleap28/plan.json")==PRIOR,"hand predecessor")
    return study.inputs(root,design())


def signal(s,measured):
    """MuJoCo free-joint angular velocity is body-local. Map its z projection to world."""
    import numpy as np
    scene=s.env
    w,x,y,z=scene.p.q[:,19:].numpy().T
    a,b,c=scene.p.v[:,19:].numpy().T
    omega=2*(x*z-w*y)*a+2*(y*z+w*x)*b+(1-2*(x*x+y*y))*c
    supported=scene.p.support.numpy() & (scene.age.numpy()>=s.hand.SETTLE)
    values=np.stack((supported.astype(float),omega,measured["event"]),1)
    check(values.shape==(1024,3) and np.isfinite(values).all(),"hand inputs")
    return values


def request(values,arm,seed):
    import numpy as np
    check(arm in ARMS and values.shape==(1024,3) and np.isfinite(values).all(),"decision")
    draw=np.random.default_rng(seed).permutation(1024)
    selected=draw[:128]
    support,omega,motion=values.T
    # Raw movement ranks serve as a simple control. Break tied scores by the shared draw.
    if arm!="random":
        score=motion if arm=="motion" else support*4+np.tanh(omega)*(-1 if arm.startswith("slow") else 1)
        def top(pool,n):
            return pool[np.argsort(-score[pool],kind="stable")[:n]]
        if arm.endswith("16"):
            selected=np.r_[top(selected,112),top(draw[128:],16)]
        else:
            selected=top(draw,128)
    mask=np.zeros((32,1024),dtype=bool)
    mask[:,selected]=True
    return mask


def branch(root,folder,j):
    import numpy as np
    s,initial=study.open_state(root,j)
    trace=[]
    signals=[]
    points={}
    raw=bytearray()
    for u in range(j["updates"]):
        start=time.perf_counter()
        measured,z=sim.observe(s,j,u)
        values=signal(s,measured)
        signals.append(values)
        m=request(values,j["arm"],sim.stream(j,"roster",u))
        raw.extend(rule.validate(m,1024))
        data=sim.collect(s,z,m)
        order=sim.update(s,j,u,data)
        elapsed=time.perf_counter()-start
        trace.append(dict(noise=sim.stamp(z),order=order,request=sim.stamp(m),
                          actor=sim.stamp(s.net.actor.state_dict()),seconds=elapsed))
        if u+1 in j["points"]:
            ck=folder/f"actor-{u+1}.pt"
            actor=sim.save_actor(s,ck)
            with patch.object(sim,"HAND_TEST",PANELS):
                z=sim.judge(s,ck,True)
            check(z["actor"]==actor==trace[-1]["actor"],"actor binding")
            points[str(u+1)]=dict(sha256=sha(ck),score=z)
            print(j["seed"],j["arm"],u+1,z["values"],flush=True)
    np.savez_compressed(folder/"signals.npz",values=np.stack(signals))
    (folder/"requests.bin").write_bytes(raw)
    write(folder/"trace.json",trace)
    return dict(eligible=True,parent=initial["initial"],learner=initial["learner"],points=points,
                evidence={f:sha(folder/f) for f in ("trace.json","signals.npz","requests.bin")},
                updates=j["updates"],substeps=rule.steps("hand")*len(trace))


def pair(root,j):
    import numpy as np
    common=set()
    results={}
    for k in j["needs"]:
        r=study.receipt(root,k)
        spec=r["job"]
        arm=spec["arm"]
        check(all(j[f]==spec[f] for f in ("seed","age","future","order","phase")),"pair")
        folder=root/"runs"/k
        check(all(sha(folder/f)==v for f,v in r["evidence"].items()),"raw evidence")
        rows=read(folder/"trace.json")
        with np.load(folder/"signals.npz",allow_pickle=False) as data:
            x=data["values"]
        check(len(rows)==len(x)==r["updates"]==32 and r["substeps"]==32*rule.steps("hand"),"work")
        common.add((r["parent"],r["learner"],sim.stamp(x[0]),tuple((v["noise"],v["order"]) for v in rows)))
        raw=bytearray()
        for u,v in enumerate(rows):
            seed=sim.stream(spec,"roster",u)
            m=request(x[u],arm,seed)
            check(sim.stamp(m)==v["request"],"replay")
            if arm.endswith("16"):
                check(int((m[0]!=request(x[u],"random",seed)[0]).sum())==32,"16 replacements")
            raw.extend(rule.validate(m,1024))
        check(raw==(folder/"requests.bin").read_bytes(),"action coverage")
        results[arm]={}
        check(set(r["points"])=={"16","32"},"checkpoints")
        for u,v in r["points"].items():
            score=v["score"]
            panels=score["detail"]["raw"]
            check(sha(folder/f"actor-{u}.pt")==v["sha256"] and
                  rows[int(u)-1]["actor"]==score["actor"],"policy")
            check(list(PANELS)==score["detail"]["panels"] and
                  sim.hand_detail(list(PANELS),panels)==score["detail"],"native judge")
            counts=[sum(t[key] for t in panels)for key in ("success","drop","limit")]
            check(counts==score["values"],"counts")
            cases=[v["per_case"] for v in panels]
            only=sum(y<math.pi and hold>=10 and touches>=2 and not drop and not limit for a in cases
                for y,hold,touches,drop,limit in zip(*(a[k]for k in
                ("support_yaw","hold","tip_changes","drop","limited")),strict=True))
            results[arm][u]=counts+[only]
    check(len(common)==1 and set(results)==set(ARMS),"equal state and noise")
    return dict(eligible=True,results=results)


def aggregate(root,j):
    states={k:read(root/f"state/{k}.json")["state"] for k in j["after"]}
    missing={k:v for k,v in states.items() if v!="done"}
    out=dict(eligible=not missing,missing=missing,formal_speedup=None)
    if missing:
        return out
    if j["kind"]=="summary":
        return dict(**out,ages={str(a):study.receipt(root,f"turn-{a}")["outcomes"] for a in AGES})
    pairs={}
    for k in j["after"]:
        r=study.receipt(root,k)
        u=r["job"]
        pairs[u["seed"],u["future"],u["order"]]=r["results"]
    check(len(pairs)==2*len(study.HAND),"complete identities")
    def rates(arm,point,i):
        return [[100*sum(pairs[s,f,o][arm][point][i]for f,o in DRAWS)/128
                 for s in block]for block in sim.grip.BLOCKS.values()]
    outcome={}
    for k in ARMS[1:]:
        outcome[k]={u:{field:review.summary(rates("random",u,i),rates(k,u,i))
                    for i,field in enumerate(("success","drop","limit","angle_only"))} for u in ("16","32")}
    return dict(**out,outcomes=outcome)


def measure(root,folder,job):
    kind=job["kind"]
    if kind=="source":
        prior=root.parent/"seatleap28"
        check(sha(prior/"plan.json")==read(prior/"lanes-complete.json")["plan"]==PRIOR,"released slots")
        pilots=root.parent/"seatpair28"
        key=next(k for k in read(pilots/"registration.json")["order"] if k.startswith("pair-pilot-hand-"))
        chk=study.receipt(pilots,key)
        check(chk["sham_equal"] and chk["plan"]==read(prior/"plan.json")["jobs"]["build-py42"]["hold"][2],
              "hand control")
        return dict(eligible=True,upstream=PRIOR)
    if kind=="state":
        return study.state(root,folder,job)
    if kind=="branch":
        return branch(root,folder,job)
    if kind=="pair":
        return pair(root,job)
    result=aggregate(root,job)
    write(folder/"comparison.json",result)
    return result
