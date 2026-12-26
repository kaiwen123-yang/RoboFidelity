"""Distinguish information value from prediction and downstream control on unused branch parents."""
from pathlib import Path
import hashlib
import time

from tools.rf_pool import check,sha,read,write
from tools import rf_value26 as v
from tools.rf_reconcile26 import GPU
from robofidelity import value26

PRIOR="bcc7b2f74a4494fdbb0538641581472194ad793a4a058579747e6fa2c3e4d3b2"
PARENTS=tuple(range(2319041,2319049))
AGES=(448,256)
CONTROLS=("low","random","event","signed","static_random","post_signed","post_size")


def jobs(root):
    base=root.parent
    end=read(base/"value26/lanes-complete.json")
    check(end["plan"]==PRIOR==sha(base/"value26/plan.json") and
          len(end["states"])==150 and set(end["states"].values())=={"done"},"fitting boundary")
    old=read(base/"long23/receipts/b2-tile02.json")
    check(old["plan"]==GPU,"old parents")
    jobs={}
    for u in AGES:
        fits={}
        for dt in (4,10):
            path=base/f"value26/receipts/fit-{u}-{dt}.json"
            r=read(path)
            check(r["plan"]==PRIOR and r["eligible"] and r["parents"]==list(v.TRAIN),"fit identity")
            fits[str(dt)]=sha(path)
        for seed in PARENTS:
            key=f"branches-{seed}-{u}"
            ck=v.parent(root,seed)/f"update-{u:06d}.pt"
            check(sha(ck)==old["models"][str(seed)]["ck"][str(u)],"original weight")
            jobs[key]=dict(kind="paired",cpu=True,python="py40",seed=seed,age=u,dt=.4,
                           parent=sha(ck),fits=fits)
            if u==448:
                for order in range(v.ROUNDS):
                    jobs[f"screen-{seed}-{order}"]=dict(kind="screen",cpu=True,python="py40",
                        seed=seed,order=order,needs=[key])
    return jobs


def fixed_mask_scores(p,method,random):
    """Post-hoc diagnostic only. Never pass future trajectory data to a deployable rule."""
    if method=="static_random":
        y=random[0]
    else:
        check(method in ("post_size","post_signed"),"static method")
        values=p.reshape(32,512)
        y=(values if method=="post_signed" else values.abs()).mean(0)
    return y[None].expand(32,-1)


def consistency(t,base,cheap,actual,take,names):
    """Compare directly simulated complete trajectories. Normalized advantages are cohort-dependent."""
    check(take.shape==(512,) and int(take.sum())==128,"unchanged roster")
    for k in (*names,"value"):
        mask=take.repeat(32).view(-1,*([1]*(base[k].ndim-1)))
        ref=t.where(mask,base[k],cheap[k])
        if not t.equal(ref,actual[k]):
            return dict(field=k,unequal=int((ref!=actual[k]).sum()))
    return None


def branches(root,folder,job):
    import torch as t
    import numpy as np
    lane,net,env,noise,orders,random,hi,_=v.inputs(root,job,root.parent/"next22/lib")
    before=env.snapshot()
    initial=net.keep()
    start=net.vector()
    state=hashlib.sha256(before["phys"].numpy().tobytes()).hexdigest()
    def solve(mode,low,model=None,ranks=random):
        return v.fork(env,net,lane,before,noise,ranks,hi,low,job,mode,model)
    high,h,_=solve("high",lane.physics(.4,engine=True))
    probe=high["x"][::4].clone()
    storage={str(i):{} for i in range(v.ROUNDS)}
    def changed(key,b):
        updates=[]
        for i,permutation in enumerate(orders):
            z=v.effects(net,initial,lane,b,permutation,probe)
            if job["age"]==448:
                check(bool(t.isfinite(z[0]).all()),"nonfinite policy")
                storage[str(i)][key]=z[0].clone()
            updates.append(z)
        return updates
    reference=changed("high",high)
    table={}
    faults=[]
    for code in (4,10):
        low=lane.physics(code/10,engine=True)
        cheap,c,_=solve("low",low)
        projected,norm=value26.projected(net,high,cheap)
        path=root.parent/f"value26/receipts/fit-{job['age']}-{code}.json"
        check(sha(path)==job["fits"][str(code)],"fit drift")
        model={k:t.tensor(x,dtype=t.float64) for k,x in read(path)["model"].items()}
        for method in CONTROLS:
            tag=f"{code}-{method}"
            if method=="low":
                b,summary=cheap,c
            elif method in ("static_random","post_signed","post_size"):
                ranking=fixed_mask_scores(projected,method,random)
                b,summary,_=solve("random",low,ranks=ranking)
                take=value26.select(ranking[:1])[0]
                first=consistency(t,high,cheap,b,take,lane.NAMES)
                if first:
                    faults.append(dict(arm=tag,first=first))
            else:
                b,summary,_=solve(method,low,model)
            result=changed(tag,b)
            table[tag]=dict(metrics=[v.delta(hz,z,start) for hz,z in zip(reference,result,strict=True)],
                            physical=summary,projection_norm_sq=norm)
            print(tag,summary["fall"],summary["swaps"],flush=True)
    files={}
    if job["age"]==448:
        for i,bank in storage.items():
            path=folder/f"order-{i}.pt"
            t.save(bank,path)
            files[i]=sha(path)
    return dict(eligible=not faults,faults=faults,state=state,randomness=hashlib.sha256(noise.numpy().tobytes()).hexdigest(),
                reference=h,table=table,actors=files,
                scope="Actual fixed-roster and per-action forks. Post-hoc ranks are not deployable, not upper bounds.")


def screen(root,job):
    from tools import rf_cpu_lane as lane
    from robofidelity import strict
    lane.bind(root.parent/"next22/lib")
    t=lane.t
    parent=job["needs"][0]
    r=read(root/"receipts"/(parent+".json"))
    i=str(job["order"])
    file=root/"runs"/parent/("order-"+i+".pt")
    check(sha(file)==r["actors"][i] and r["job"]["seed"]==job["seed"],"changed screen")
    actors=t.load(file,map_location="cpu",weights_only=True)
    check(set(actors)=={"high",*r["table"]},"all branches")
    ids,commands=strict.commands(False)
    how=lane.physics(.2,engine=True)
    net=lane.net(12)
    result={}
    for name,vec in actors.items():
        t.nn.utils.vector_to_parameters(vec,net.parameters())
        check(t.equal(t.nn.utils.parameters_to_vector(net.parameters()).detach(),vec),"actor load")
        score,plant=lane.drive(net,ids,commands,how)
        check(score["out_of"]==30 and score["worlds"]==36 and not plant.warnings(),"native diagnostic")
        result[name]=dict(score,actor=hashlib.sha256(vec.numpy().tobytes()).hexdigest())
        print(name,score["strict"],score["fall"],flush=True)
    return dict(eligible=True,scores=result,actors=sha(file),
                scope="Native CPU 0.2 ms. 36 diagnostic commands including 30 stop cases, never E12 credit.")


def measure(root,folder,job):
    if job["kind"]=="screen":
        return screen(root,job)
    check(job["kind"]=="paired","type")
    return branches(root,folder,job)
