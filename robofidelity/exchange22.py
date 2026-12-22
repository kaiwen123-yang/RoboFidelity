"""One replaceable slot. Fit only to paired within-parent differences in the development cohort."""
from itertools import combinations
from statistics import mean
from robofidelity import order21 as prior

DEV=prior.DEV
HOLD=prior.HOLD
START=352
ORDERS=(947131,958243,969347,980453)
ARMS=("random","absolute","exchange","pulse","matched")
POINTS=(8,32)
N=16


def group(seed,order):
    return f"p{seed}-{order}"


def cases():
    return {group(s,o)+"-"+k:dict(seed=s,parent=512,order=o,arm=k)
            for o in ORDERS for s in HOLD for k in ARMS}


def fit(initial):
    """Each parent has total weight one, irrespective of duplicate first choices.
    Four separate fits predict outcomes under the four observed permutations.
    Their jackknife spread diagnoses reliance on a single development seed.
    """
    import numpy as np
    assert tuple(initial["seeds"])==DEV and tuple(initial["features"])==prior.FEATURES
    assert tuple(initial["orders"])==prior.ORDERS
    parents={s:[] for s in DEV}
    for row in initial["examples"]:
        assert row["seed"] in parents and len(row["delta"])==4
        parents[row["seed"]].append(row)
    models=[]
    mu=np.asarray(initial["mu"])
    sd=np.asarray(initial["sd"])
    def normalize(r):return ((np.array(r["x"])-mu)/sd).clip(-4,4)
    for omit in DEV:
        x=[];y=[];w=[]
        for seed,values in parents.items():
            pairs=list(combinations(values,2))
            assert pairs
            if seed==omit:continue
            for a,b in pairs:
                x.append(normalize(a)-normalize(b))
                y.append((np.array(a["delta"])-np.array(b["delta"])).ravel())
                w.append(1/len(pairs))
        x=np.asarray(x);y=np.asarray(y)
        w=np.array(w)/sum(w)
        mat=np.linalg.solve(x.T@(w[:,None]*x)+.25*np.eye(x.shape[1]),x.T@(w[:,None]*y))
        models.append(mat.tolist())
    return dict(dev=list(DEV),mu=mu.tolist(),sd=sd.tolist(),coeff=models,features=list(prior.FEATURES),
                training_orders=list(prior.ORDERS),cut_orders=3,cut_folds=9)


def prepare(model,torch,device):
    assert tuple(model["dev"])==DEV and tuple(model["features"])==prior.FEATURES
    assert (model["cut_orders"],model["cut_folds"])==(3,9)
    return tuple(torch.as_tensor(model[k],device=device,dtype=torch.float32) for k in ("mu","sd","coeff"))


def replace_slot(features,draw,params):
    """Preserve the first three random seats, compare gains to the fourth, and permit one swap."""
    import torch as t
    mu,sd,coeff=params
    z=((features-mu)/sd).clamp(-4,4)
    delta=z-z[draw[3]]
    predictions=(delta@coeff).reshape(len(DEV),len(draw),4,2)
    by_order=predictions.mean(0)
    by_fold=predictions.mean(2)
    good=((by_order[:,:,0]>0)&(by_order[:,:,1]<=0)).sum(1)>=3
    good&=((by_fold[:,:,0]>0)&(by_fold[:,:,1]<=0)).sum(0)>=9
    avg=by_order.mean(1)
    good&=(avg[:,0]>0)&(avg[:,1]<=0)
    good[draw[:4]]=False
    # Lower of the two middle success forecasts. No downstream outcomes enter.
    score=by_order[:,:,0].sort(dim=1).values[:,1]
    if not bool(t.isfinite(predictions).all()):raise ValueError("invalid order response")
    selected=t.where(good.any(),score.masked_fill(~good,-t.inf).argmax(),draw[3])
    return selected,good,avg


def summary(groups):
    assert len(groups)==len(HOLD)*len(ORDERS)
    assert {(g["seed"],g["order"]) for g in groups}=={(s,o) for s in HOLD for o in ORDERS}
    out={}
    for m in ARMS:
        out[m]=dict(changed=sum(g["arms"][m]["changed"] for g in groups),
              changed_runs=sum(g["arms"][m]["changed"]>0 for g in groups),
              offered=sum(g["arms"][m]["offered"] for g in groups),
              passed=mean(g["arms"][m]["passed"] for g in groups),
              falls=mean(g["arms"][m]["falls"] for g in groups),
              limits=sum(g["arms"][m]["limits"] for g in groups))
    contrast={}
    for m,ref in [("exchange","random"),("exchange","absolute"),("pulse","random"),
                  ("absolute","random"),("exchange","matched"),("matched","random")]:
        def change(g):
            x,y=g["arms"][m],g["arms"][ref]
            return [x["passed"]-y["passed"],x["falls"]-y["falls"]]
        tails=[prior.label([change(g) for g in groups if g["seed"]==s]) for s in HOLD]
        by_order=[list(map(mean,zip(*(change(g) for g in groups if g["order"]==o)))) for o in ORDERS]
        mu=list(map(mean,zip(*tails)))
        passed=(out[m]["limits"]==0 and mu[1]>=0 and mu[3]<=0 and all(x>0 and y<=0 for x,y in by_order))
        contrast[m+"_"+ref]=dict(means=mu,orders=by_order,by_seed=tails,consistent=passed)
    return dict(arms=out,contrast=contrast,allocated=len(groups)*32*32*4,
                interpretation="CPU continuation. Same control budget. No GPU speed or formal E12 claim.")
