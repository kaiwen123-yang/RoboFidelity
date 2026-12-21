"""Prospective CPU interventions. The first three worlds in a draw form a common parent set."""
from statistics import mean

SEEDS=(8445,8446,8447,8448)
PARENTS=(320,128,448)
ORDERS=(704211,814213)
ARMS=("minus","random","best","last","event","net4","event4","net32")
POINTS=(8,32)
N=16


def groups():
    return [(s,u,o) for u in PARENTS for o in ORDERS for s in SEEDS]


def key(seed,parent,order):
    return f"b{seed}-{parent}-{order}"


def cases():
    return {key(*g)+"-"+m:dict(seed=g[0],parent=g[1],order=g[2],arm=m) for g in groups() for m in ARMS}


def effect(rows):
    """Keep discordant signs and blocked inference units. No trajectory pooling as independent trials."""
    output={}
    for alt,ref in (("random","minus"),("best","minus"),("last","minus"),("best","random"),
                    ("best","last"),("event","random"),("net4","random"),("event4","random"),
                    ("net32","random"),("net32","event4")):
        pairs=[]
        for g in rows:
            a,b=g["arms"][alt],g["arms"][ref]
            pairs.append(dict(seed=g["seed"],parent=g["parent"],order=g["order"],
                 passed=[a["passed"][i]-b["passed"][i] for i in (0,1)],
                 fall=[a["falls"][i]-b["falls"][i] for i in (0,1)],
                 limit=a["limits"][-1]-b["limits"][-1],delta=a["steps"]-b["steps"]))
        seeds=sorted(set(p["seed"] for p in pairs))
        by_seed={str(s):[mean(p["passed"][i] for p in pairs if p["seed"]==s) for i in (0,1)] for s in seeds}
        output[alt+"_"+ref]=dict(by_seed=by_seed,
              passed_mean=[mean(v[i] for v in by_seed.values()) for i in (0,1)],
              fall_mean=[mean(p["fall"][i] for p in pairs) for i in (0,1)],
              limits=sum(p["limit"] for p in pairs),
              cost_difference=sorted(set(p["delta"] for p in pairs)),
              positive=sum(p["passed"][-1]>0 for p in pairs),negative=sum(p["passed"][-1]<0 for p in pairs),
              ties=sum(p["passed"][-1]==0 for p in pairs))
    return output
