"""Continuations under the original high-history controller. Post selectors are diagnostic only."""
from __future__ import annotations
from collections import Counter

from robofidelity import forecast27 as forecast, history27 as learner, exchange26 as ex, value26
from tools import rf_cpu_lane as lane, rf_value26 as value, rf_history27 as history, rf_exchange26 as old
from tools.rf_pool import check,read,sha,write
from tools.rf_reconcile26 import signature

TRANSFER="1b32babeb34387f8f8682bdb87dc4fdfc6c87763db467eb5c20f478c5d526d7d"
PARENT="8a27e37ea8bfb1d364848f3d299b423d2e822a2aa33edd92e4baa3600aa49f41"
WINDOWS=(1,7,11)
DURATIONS=(1,4,8,16,32)
REPS=8
ROSTER=128
ORDERS=2
CONTROLS=("energy","metric","event","physical","random")
COMPARE=(*CONTROLS,"early","cross","post","periodic","low")


def source(root):
    d=root.parent/"history27"
    check(sha(root.parent/"transfer27/plan.json")==TRANSFER and sha(d/"plan.json")==PARENT,"upstream")
    items={}
    for age in history.AGES:
        for k in [f"fit-{age}"]+[f"hold-{age}-{s}" for s in history.VALID]:
            p=d/f"receipts/{k}.json"
            r=read(p)
            check(r["id"]==k and r["plan"]==PARENT and r["eligible"] and r["job"]["age"]==age,"signed input")
            if k.startswith("hold-"):
                check(r["labels"]==sha(d/f"runs/{k}/labels.npz") and
                      sha(history.checkpoint(d,r["job"]["seed"],age))==r["job"]["parent"],"input file")
            else:
                check(r["parents"]==list(history.TRAIN) and not set(r["parents"])&set(history.VALID),"training samples")
            items[k]=sha(p)
    return items


def design(items):
    d=dict(source=dict(kind="source",inputs=signature(items)),
           release=dict(kind="release",needs=["source"],hold=["../transfer27/lanes-complete.json#plan","==",TRANSFER]))
    for age in history.AGES:
        for s in history.VALID:
            k=f"hold-{age}-{s}"
            d[f"probe-{age}-{s}"]=dict(kind="probe",age=age,seed=s,windows=list(WINDOWS),
                reps=REPS,orders=ORDERS,receipt=items[k],fit=items[f"fit-{age}"],needs=["release"])
    d["report"]=dict(kind="report",after=list(d))
    return {k:dict(v,cpu=True,python="py40") for k,v in d.items()}


def jobs(root):
    return design(source(root))


def key(seed,age,u,i):
    check(seed in history.VALID and age in history.AGES and u in WINDOWS and 0<=i<REPS,"continuation key")
    return 981000000000+(seed-history.VALID[0])*10000000+age*10000+u*100+i*4


def splice(t,hi,lo,mask):
    """A fixed roster permits per-world splicing of trajectories before the advantage normalization."""
    check(mask.shape==(512,) and int(mask.sum())==ROSTER and set(hi)==set(lo)==set(lane.NAMES)|{"adv","value"},
          "fixed quota")
    ids=mask.repeat(32)
    batch={}
    for field in (*lane.NAMES,"value"):
        a,b=hi[field],lo[field]
        check(a.shape==b.shape and a.shape[0]==16384,"time-major block")
        batch[field]=t.where(ids.view(-1,*([1]*(a.ndim-1))),a,b)
    adv=batch["value"]-batch["old"]
    batch["adv"]=(adv-adv.mean())/(adv.std()+1e-8)
    return batch


def prefixes(t,net,hi,lo,z):
    """Truncate and bootstrap at each horizon. Do not reuse the full-window GAE at earlier cuts."""
    with t.no_grad():
        def energy(b,steps):
            if steps==32:
                q=b
            else:
                groups=[b[k][:steps*512].split(512) for k in lane.NAMES]
                q=lane.batch(list(zip(*groups,strict=True)))
            phi=net.actor[:-1](q["x"])
            phi=t.cat((phi,t.ones_like(phi[:,:1])),1)
            return (phi*(q["value"]-q["old"])[:,None]).reshape(steps,512,-1).double()
        out=[]
        for steps in DURATIONS:
            delta=energy(lo,steps)-energy(hi,steps)
            g=z[:steps].double()/net.logstd.detach().exp().double()
            square=(g.square().sum(2)*delta.square().sum(2)).sum(0)
            summed=t.bmm(g.permute(1,2,0),delta.transpose(0,1)).flatten(1)
            result=ex.targets(square,summed,steps*512,steps*64,128)[0]
            check(bool(t.isfinite(result).all()) and float(result.min())>=0 and float(result.sum())>0,"energy")
            out.append(result)
        check(t.equal(out[-1],ex.supervision(net,hi,lo,z)[:,0]),"full clock identity")
        return t.stack(out)


def causals(t,v,n,model):
    scores=ex.predict(v,model)
    actions=dict(energy=scores[:,0],metric=scores[:,1],event=value26.rank(v,"event"),
                 physical=value26.rank(v,"physical"),random=n)
    check(all(bool(t.isfinite(row).all()) for row in actions.values()),"scores")
    return actions


def held_rank(p,i):
    """Only the other labelled continuations. Never use p[i], even through a fitted normalization."""
    check(len(p)>1 and 0<=i<len(p),"exclusion")
    return sum(p[j] for j in range(len(p)) if j!=i)/(len(p)-1)


def summary(bank,scores):
    import numpy as np
    d={}
    tests={k:v.double().numpy() for k,v in scores.items()}
    n=len(bank)
    target=forecast.shares(bank[:,-1])
    for j,k in enumerate(DURATIONS):
        result=forecast.repeated(bank[:,j],128,tests)
        src=forecast.shares(bank[:,j])
        d[k]=dict(same_horizon=result,full_same=float(np.mean([forecast.hit(target[i],src[i],128) for i in range(n)])),
                  full_other=float(np.mean([forecast.hit(target[i],held_rank(src,i),128) for i in range(n)])))
    check(abs(d[32]["full_other"]-d[32]["same_horizon"]["cross"][-1])<1e-10,"cross-validation")
    return d


def learning(t,net,start_params,base,simulations,bank,scores,j,u):
    import numpy as np
    p=forecast.shares(bank[:,-1])
    data=[]
    means={k:[] for k in COMPARE}
    for i,(hi,lo,periodic) in enumerate(simulations):
        picks={**scores,"early":t.from_numpy(bank[i,0]),"post":t.from_numpy(p[i]),
               "cross":t.from_numpy(held_rank(p,i))}
        choice={k:ex.score_mask(v.reshape(1,-1))[0] for k,v in picks.items()}
        batches={k:splice(t,hi,lo,m) for k,m in choice.items()}
        batches.update(low=lo,periodic=periodic)
        probe=hi["x"][::4].clone()
        session=[]
        for o in range(j["orders"]):
            random=t.Generator().manual_seed(key(j["seed"],j["age"],u,i)+o+1)
            order=lane.orders(random,16384)
            check(len(order)==4,"32 optimizer steps")
            ref=value.effects(net,start_params,lane,hi,order,probe)
            results={}
            for k in COMPARE:
                changed=value.effects(net,start_params,lane,batches[k],order,probe)
                diff=value.delta(ref,changed,base)
                results[k]=diff
                means[k].append(diff)
            session.append(results)
        data.append(dict(index=i,order=session,masks={k:old.fingerprint(v) for k,v in choice.items()}))
    check(t.equal(net.vector(),base),"parent model changed")
    return data,{name:{k:float(np.mean([row[k] for row in rows])) for k in rows[0]} for name,rows in means.items()}


def observation(t,net,env,hi,lo,state,z,scores,j,u,probe_truth=True):
    import numpy as np
    def rollout(m,noise,rank=None):
        b,expense,_=value.fork(env,net,lane,state,noise,rank,hi,lo,j,m)
        return b,expense
    bank=[]
    simulations=[]
    traces=[]
    initial=net.keep()
    base=net.vector()
    suffixes=set()
    for i in range(j["reps"]):
        g=t.Generator().manual_seed(key(j["seed"],j["age"],u,i))
        future=t.randn(31,512,12,generator=g)
        suffix=old.fingerprint(future)
        check(suffix not in suffixes and suffix!=old.fingerprint(z[1:]),"duplicate future")
        suffixes.add(suffix)
        noise=t.cat((z[:1],future))
        cheap,low_cost=rollout("low",noise)
        env.restore(state)
        cycle,periodic_cost=history.advance(t,net,env,noise,None,hi,lo,"periodic",None,j["age"])
        reference,high_cost=rollout("high",noise)
        check(periodic_cost["substeps"]==655360 and high_cost["substeps"]==1638400 and
              low_cost["substeps"]==327680,"step count")
        check(t.equal(cheap["x"][:512],reference["x"][:512]) and
              t.equal(cheap["a"][:512],reference["a"][:512]),"common first action")
        measured=None
        if i==0 and probe_truth:
            ranks=scores["energy"]
            take=ex.score_mask(ranks[None])[0]
            actual,measured=rollout("random",noise,ranks[None].expand(32,-1))
            expected=splice(t,reference,cheap,take)
            check(measured["substeps"]==655360 and all(t.equal(expected[k],actual[k]) for k in expected),
                  "physical mixture, normalization or flags differ")
        tag=prefixes(t,net,reference,cheap,noise)
        check(not bank or t.equal(tag[0],bank[0][0]),"future leaked into first decision")
        bank.append(tag)
        simulations.append((reference,cheap,cycle))
        traces.append(dict(suffix=suffix,low=low_cost,high=high_cost,periodic=periodic_cost,mixed_check=measured))
        print(j["seed"],j["age"],u,i,"records",len(simulations),flush=True)
    raw=t.stack(bank).numpy()
    causal=summary(raw,scores)
    metrics,average=learning(t,net,initial,base,simulations,raw,scores,j,u)
    return raw,dict(history=traces,forecast=causal,optimization=metrics,average=average)
def probe(root,folder,j):
    import numpy as np
    earlier=root.parent/"history27"
    seed,age=j["seed"],j["age"]
    check(seed in history.VALID and age in history.AGES and j["reps"]==REPS and j["orders"]==ORDERS
          and tuple(j["windows"])==WINDOWS,"protocol")
    k=f"hold-{age}-{seed}"
    a=earlier/f"receipts/{k}.json"
    r=read(a)
    data=earlier/f"runs/{k}/labels.npz"
    check(sha(a)==j["receipt"] and r["plan"]==PARENT and r["eligible"] and sha(data)==r["labels"],
          "prior validation")
    with np.load(data,allow_pickle=False) as z:
        features=z["x"].copy()
    t,net,env,hi,lo=history.inputs(earlier,r["job"])
    fitted,source_fit=history.trained(earlier,age)
    check(j["fit"]==source_fit==r["fit"],"fit receipt")
    noise,coins=(history.generator(t,seed,age,i) for i in (0,1))
    results={}
    banks={}
    for u in range(1,max(j["windows"])+1):
        start=env.snapshot()
        z=t.randn(32,512,12,generator=noise)
        uniform=t.rand(512,generator=coins)
        v=learner.first_action(net,env,lane,z[0],age)
        check(old.fingerprint(start["phys"])==r["windows"][u-1]["initial"] and
              np.array_equal(v.numpy(),features[u-1]),"continuous state reconstruction")
        if u in j["windows"]:
            scores=causals(t,v,uniform,fitted)
            raw,study=observation(t,net,env,hi,lo,start,z,scores,j,u)
            results[u]=dict(first=old.fingerprint(z[0]),initial=old.fingerprint(start["phys"]),
                            clock_max=int(start["clock"].max()),stopped=int((v[:,0]==0).sum()),**study)
            banks["energy_"+str(u)]=raw
            banks["causal_"+str(u)]=np.stack([scores[k].numpy() for k in CONTROLS])
        # Only the old high-precision history carries to the next start.
        if u<max(j["windows"]):
            _,cost,_=value.fork(env,net,lane,start,z,None,hi,lo,j,"high")
            expected=r["windows"][u-1]["reference"]
            check(all(cost[m]==expected[m] for m in ("newton","reward","substeps","fall","bad","swaps")),"history")
    target=folder/"branches.npz"
    np.savez_compressed(target,**banks)
    return dict(eligible=True,results=results,branches=sha(target),columns=list(CONTROLS),
                scope="Native paired suffixes. Model frozen between starts. New PPO updates are independent diagnostics.")


def aggregate(entries):
    import statistics as st
    from tools.rf_review27 import summary as interval
    data={}
    for age in history.AGES:
        rows=[entries.get(f"probe-{age}-{s}") for s in history.VALID]
        if not all(rows):
            continue
        timing={}
        for u in WINDOWS:
            part=[r["results"][str(u)] for r in rows]
            table={}
            for k in DURATIONS:
                terms=[e["forecast"][str(k)] for e in part]
                table[k]=dict(proxy=forecast.mean([r["same_horizon"] for r in terms]),
                              full_same=st.mean(r["full_same"] for r in terms),
                              full_other=st.mean(r["full_other"] for r in terms))
            updates={}
            for arm in COMPARE:
                def measure(a,m):
                    return [[row["average"][a][m] for row in part]]
                updates[arm]={name:dict(mean=st.mean(measure(arm,name)[0]),
                    relative_to_random=interval(measure("random",name),measure(arm,name),"ratio")
                    if min(measure("random",name)[0])>0 else None)
                    for name in ("actor_sse","kl","adam_m","adam_v","total_l2")}
            timing[u]=dict(horizons=table,optimization=updates)
        data[age]=timing
    return dict(eligible=len(data)==len(history.AGES),ages=data,
                parents=list(history.VALID),windows=list(WINDOWS),suffixes=REPS,
                scope="Average permutations and suffixes inside parent. No external policy or wall-clock credit.")


def measure(root,folder,job):
    if job["kind"]=="source":
        actual=source(root)
        return dict(eligible=signature(actual)==job["inputs"],bound=actual)
    if job["kind"]=="release":
        return dict(eligible=read(root.parent/"transfer27/lanes-complete.json")["plan"]==TRANSFER and
                    read(root.parent/"history27/lanes-complete.json")["plan"]==PARENT)
    if job["kind"]=="probe":
        return probe(root,folder,job)
    check(job["kind"]=="report","task")
    states={k:read(root/f"state/{k}.json")["state"] for k in job["after"]}
    items={}
    for k,state in states.items():
        if state=="done" and k.startswith("probe-"):
            q=read(root/f"receipts/{k}.json")
            check(q["plan"]==sha(root/"plan.json") and q["id"]==k and q["eligible"]
                  and q["branches"]==sha(root/f"runs/{k}/branches.npz"),"receipt")
            items[k]=q
    comparison=dict(**aggregate(items),states=dict(Counter(states.values())))
    write(folder/"comparison.json",comparison)
    return comparison
