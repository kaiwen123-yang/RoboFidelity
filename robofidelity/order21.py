"""A fixed split by policy, never by trajectory, checkpoint, or minibatch order."""
from statistics import mean

N=16
POINTS=(8,32)
SEEDS=tuple(range(941001,941025))
DEV=SEEDS[::2]
HOLD=SEEDS[1::2]
ORDERS=(823041,834047,845057,856061)
SINGLE=("random","event","best","last")
EXTRA=("tail","safe","net32","stable32")
FEATURES=("signed","rank","swap","lock","stop","error","tilt","joint_speed","action_jump","force")


def arms(s):
    assert s in SEEDS
    return ("minus",*SINGLE,*(() if s in DEV else EXTRA))


def name(s,o,m):
    return f"b{s}-{o}-{m}"


def cases():
    return {name(s,o,m):dict(seed=s,parent=512,order=o,arm=m)
            for s in (*DEV,*HOLD) for o in ORDERS for m in arms(s)}


def label(rows):
    # Outcomes remain in success and fall counts. The two adverse tails
    # may occur at different optimizer orders. Never subtract the two.
    assert len(rows)==4
    success,falls=zip(*rows)
    return [mean(success),mean(sorted(success)[:2]),mean(falls),mean(sorted(falls)[-2:])]


def fit(examples):
    import numpy as np
    # Equal total mass per seed even when two rules select the same world.
    assert {r["seed"] for r in examples}==set(DEV)
    x=np.array([r["x"] for r in examples],float)
    y=np.array([label(r["delta"]) for r in examples],float)
    w=np.array([1/sum(v["seed"]==r["seed"] for v in examples) for r in examples])
    w/=w.sum()
    mu=w@x
    sd=np.sqrt(w@((x-mu)**2)).clip(1e-4)
    z=((x-mu)/sd).clip(-4,4)
    center=w@y
    mat=np.linalg.solve(z.T@(w[:,None]*z)+.25*np.eye(z.shape[1]),z.T@(w[:,None]*(y-center)))
    return dict(seeds=list(DEV),orders=list(ORDERS),features=list(FEATURES),
                mu=mu.tolist(),sd=sd.tolist(),bias=center.tolist(),matrix=mat.tolist(),
                examples=examples,scope="Mean and worst-half means across four training permutations. "
                "First-action intervention only. Stable32 tests transfer out of that regime.")


def stats(pairs):
    assert {p["seed"] for p in pairs}==set(HOLD)
    methods={}
    for a,b in [("best","minus"),("random","minus"),("event","minus"),("last","minus"),
                ("tail","minus"),("safe","minus"),("best","random"),("tail","random"),
                ("safe","random"),("net32","random"),("stable32","random"),("stable32","net32")]:
        rows=[]
        for p in pairs:
            z=p["arms"]
            delta=[[z[a][i][0]-z[b][i][0],z[a][i][1]-z[b][i][1]] for i in range(4)]
            rows.append(dict(seed=p["seed"],delta=delta,tail=label(delta),
                       flips=bool(min(d[0] for d in delta)<0<max(d[0] for d in delta)),
                       clean=not any(t[2] for t in z[a])))
        out=[mean(r["tail"][i] for r in rows) for i in range(4)]
        by_order=[list(map(mean,zip(*(r["delta"][i] for r in rows)))) for i in range(4)]
        methods[a+"_"+b]=dict(rows=rows,means=out,orders=by_order,flip_seeds=sum(r["flips"] for r in rows),
            consistent=bool(all(p>0 and f<=0 for p,f in by_order) and out[1]>=0 and out[3]<=0 and
                            all(r["clean"] for r in rows)))
    return methods
