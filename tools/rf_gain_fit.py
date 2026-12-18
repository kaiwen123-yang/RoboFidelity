"""Only the 32 previous development panels may contribute to the frozen models."""
import argparse
from pathlib import Path
import sys
import time
import torch as t
import torch.nn.functional as fn

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_gain_labels as lab, rf_gain_rules as rules, rf_world_rank as rank
from tools.rf_world_state import DEV,TEST,STARTS,UPDATES,check,load,digest,save,key
from tools.rf_gain_queue import tasks


def fit_physics(x,target,event,gate,axis):
    """Predict log TD distortion without exchange, and correct vs introduce vs unchanged exchange."""
    t.manual_seed(388217+(axis=="L"))
    width=x.shape[1]
    level=target.mean().clamp_min(1.e-12)
    y=t.log1p(target/level).float()
    x=x.float()
    model=t.nn.Sequential(t.nn.Linear(width,48),t.nn.Tanh(),t.nn.Linear(48,24),t.nn.Tanh(),t.nn.Linear(24,5))
    opt=t.optim.AdamW(model.parameters(),lr=.003,weight_decay=.005)
    check(int(gate.sum())>=32,"too few candidates")
    # All eligible observations contribute, no reweighting of rare event labels.
    for epoch in range(16):
        for ix in t.randperm(len(x)).split(1024):
            out=model(x[ix])
            loss=fn.mse_loss(out[:,:2],y[ix])
            active=gate[ix]
            if active.any():
                loss+=.35*fn.cross_entropy(out[active,2:],event[ix][active])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            t.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
    def weights(i):return model[i].weight.detach().T.tolist(),model[i].bias.detach().tolist()
    a,b=weights(0);c,d=weights(2);e,f=weights(4)
    return dict(a=a,b=b,c=c,d=d,e=e,f=f,level=float(level))


def component_targets(z,axis,ref):
    def smooth(k):
        return z[k+"_parts"].double()[...,[0,2,3,4]].sum(-1)
    y=t.stack([(smooth(k)-smooth(ref)).square() for k in (axis,"H")],-1)
    low=z[axis+"_swap"]!=z[ref+"_swap"]
    high=z["H_swap"]!=z[ref+"_swap"]
    label=(low&~high).long()+2*(~low&high).long()
    return y,label


def costs(r,method):
    return t.tensor([q["metrics"][method][0] for q in r["orders"]],dtype=t.double)


def signed_gains(home,other):
    v=(home-other)/(home+other+1.e-16)
    pooled=(home.mean()-other.mean())/(home.mean()+other.mean()+1.e-16)
    agreement=abs(t.sign(v).mean())
    return t.stack([v[0],pooled,pooled*agreement])


def multi_ridge(x,y,alpha):
    return t.linalg.solve(x.T@x+alpha*len(x)*t.eye(x.shape[1],dtype=x.dtype),x.T@y)


def set_beta(x,y):
    scale=x.square().mean(0).sqrt().clamp_min(.02)
    return multi_ridge(x/scale,y,.35)/scale


def train_axis(root,axis,plan,old_model):
    prior=root.parent/"worlds18"
    sets=[];targets=[];examples=[];point_labels=[]
    bundles=[];local=[];labels=[];masks=[]
    cols=None
    for seed,u,p in tasks("labels"):
        check(seed in DEV and seed not in TEST,"isolation")
        name=key(seed,u,p)
        path=root/"labels"/(name+".json")
        check(digest(path)==load(root/"labels.json")["records"][name],"labels changed")
        data=lab.read(prior,seed,u,p)
        nets=lab.st.networks(prior,seed,u)
        r=load(path)
        check(r["parent"]==digest(prior/"receipts"/(name+".json")) and r["source"]==digest(lab.__file__),
              "source changed")
        rows=[v for v in r["blocks"] if v["axis"]==axis]
        check([v["start"] for v in rows]==list(STARTS),"window list")
        for i,b in enumerate(rows):
            check([v["order"] for v in b["orders"]]==plan["fit_orders"],"permutation")
            z=lab.block(data,i)
            x,point,latent,_=rules.inputs(rank.prior(z),nets,old_model,axis)
            cols=point.shape[-1]
            bundles.append(x)
            y,c=component_targets(z,axis,lab.AXES[axis])
            local.append(y);labels.append(c);masks.append(x[...,0]>0)
            home=costs(b,"rnd0")
            for j,a,l,d,h in b["pairs"]:
                for drop,add,suffix in ((a,l,"a"),(d,h,"b")):
                    examples.append(t.stack([x[j,drop],x[j,add]]))
                    point_labels.append(signed_gains(home,costs(b,str(j)+suffix)))
            names=["rnd0",*sorted(set(b["whole"])-{"rnd0"})]
            feats=rules.set_parts(point,latent,t.stack([lab.unpack(b["whole"][k]) for k in names]))
            for j,k in enumerate(names[1:],1):
                sets.append((seed,feats[j]-feats[0]))
                targets.append(signed_gains(home,costs(b,k))[1])
    raw=t.stack(bundles).flatten(0,2)
    mean=raw.mean(0);sd=raw.std(0).clamp_min(1.e-8)
    scaled=((raw-mean)/sd).clamp(-5,5)
    z=((t.stack(examples)-mean)/sd).clamp(-5,5)
    phi=t.cat([z,z.square(),z*z[...,:1],z*z[...,3:4],z*z[...,26:27]],-1)
    betas=multi_ridge(phi[:,1]-phi[:,0],t.stack(point_labels),.2)
    linear={k:betas[:,j].tolist() for j,k in enumerate(("first","mean","stable"))}
    linear.update(mean_x=mean.tolist(),sd_x=sd.tolist())
    ys=t.stack(local).flatten(0,2)
    es=t.stack(labels).flatten()
    gate=t.stack(masks).flatten()
    check(not bool((es[~gate]!=0).any()),"missed swap")
    net=fit_physics(scaled,ys,es,gate,axis)
    ids=t.tensor([s for s,x in sets])
    matrix=t.stack([x for _,x in sets])
    y=t.stack(targets)
    all_fit=set_beta(matrix,y)
    guard=t.stack([all_fit,*[set_beta(matrix[ids!=s],y[ids!=s]) for s in DEV]],1)
    q=dict(additive=set_beta(matrix[:,:cols],y)[:,None].tolist(),
           joint=all_fit[:,None].tolist(),guard=guard.tolist())
    return dict(linear=linear,q=q,net=net,predecision=len(raw),single=len(examples),
                portfolios=len(targets),events=t.bincount(es,minlength=3).tolist())


def fit(root):
    lab.st.bind()
    plan=lab.check_inputs(root)
    batch=load(root/"labels.json")
    check(not batch["failed"] and set(batch["records"])=={key(*x) for x in tasks("labels")},"development")
    old=rank.validate_model(root.parent/"worlds18")
    start=time.monotonic()
    models={}
    for axis in lab.AXES:
        models[axis]=train_axis(root,axis,plan,old)
        print("fit",axis,models[axis]["single"],models[axis]["portfolios"],flush=True)
    out=dict(schema="rf.gain.fit.v1",source=digest(__file__),rules=digest(rules.__file__),
             design=digest(root/"design.json"),labels=digest(root/"labels.json"),dev=list(DEV),
             orders=plan["fit_orders"],fit=models,seconds=time.monotonic()-start)
    save(root/"models/gain.json",out)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    args=cli.parse_args()
    fit(args.root)
