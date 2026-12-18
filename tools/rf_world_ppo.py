"""CPU-only matched 32-Adam-step interventions on identical frozen parent trajectories."""
from __future__ import annotations
import copy
from pathlib import Path
import sys
import time
import numpy as np
import torch as t
from torch.distributions import Normal

from tools import rf_world_state as st
from tools.rf_world_state import N,STARTS,SEEDS,DEV,TEST,UPDATES,ROOT,key,check,load,save,digest
from p07.objectives import curvature

AXES={"L":"Q","N":"T"}
PERMS=(27101,27102)
K=4
FAMILIES=("track","exchange","hold","termination","bootstrap","label")


def read(root,seed,u,p):
    name=key(seed,u,p)
    record=load(root/"receipts"/(name+".json"))
    path=root/"raw"/(name+".npz")
    check(record["design"]==digest(root/"design.json") and record["file"]==digest(path) and
          record["source"]==digest(st.__file__) and not record["trial"] and not record["warnings"]
          and (record["seed"],record["update"],record["panel"])==(seed,u,p),"state input")
    with np.load(path,allow_pickle=False) as f:
        a={k:t.from_numpy(f[k]) for k in f.files if k!="state"}
    check(a["time"].tolist()==[start+j for start in STARTS for j in range(32)],"time identity")
    return a


def block(a,i):
    return {k:v[i*32:(i+1)*32] for k,v in a.items()}


def variant(z,k):
    return z[k+"_parts"],z[k+"_label"],z[k[0]+"_term"]


def mix(lo,hi,mask):
    check(mask.dtype==t.bool and mask.shape==(32,N) and bool((mask.sum(1)==K).all()),"unequal allocation")
    return tuple(t.where(mask if x.ndim==2 else mask[...,None],y,x) for x,y in zip(lo,hi))


def permutations(start,perm):
    gen=t.Generator().manual_seed(perm+1000*start)
    return t.stack([t.randperm(32*N,generator=gen) for _ in range(4)]).reshape(32,4*N)


def mask(score):
    check(score.shape==(32,N) and bool(t.isfinite(score).all()),"score")
    rank=t.argsort(score,descending=True,stable=True)
    return t.zeros_like(score,dtype=t.bool).scatter_(1,rank[:,:K],True)


def random_mask(seed,u,p,start,j):
    rng=t.Generator().manual_seed(19700000+seed*1000000+u*1000+p*500+start+j*10000000000)
    return mask(t.rand((32,N),generator=rng))


def advantages(z,values):
    parts,lab,done=values
    td=parts.sum(-1)-z["old"]
    gae=td.clone()
    for i in range(30,-1,-1):
        gae[i]+=.99*.95*gae[i+1]*(~done[i])
    returns=(gae+z["old"]).flatten()
    adv=returns-z["old"].flatten()
    return returns,(adv-adv.mean())/(adv.std()+1.e-8),lab.flatten(0,1),done.flatten()


class Replay:
    """Share inputs and compiled allocations only. Restore weights and both Adam moments each time."""
    def __init__(self,nets,z,probe,u,start,perm):
        self.z=z
        self.probe=probe["obs"].flatten(0,1)
        self.u=u
        self.actor,self.critic,self.aux,ls,opt=copy.deepcopy(nets)
        self.ls=t.nn.Parameter(ls)
        self.trunk=self.actor[:-1]
        self.params=[*self.actor.parameters(),*self.critic.parameters(),self.ls,*self.aux.parameters()]
        self.optimizer=t.optim.Adam(self.params)
        self.optimizer.load_state_dict(opt)
        self.original=[p.detach().clone() for p in self.params]
        self.moments=[(a,a.clone()) for p in self.params for a in self.optimizer.state[p].values()]
        check(len(self.params)==17 and len(self.moments)==51,"optimizer layout")
        self.before=t.nn.utils.parameters_to_vector(self.actor.parameters()).detach()
        self.scale=t.tensor([.18,.32,.4]*4)
        self.obs=z["obs"].flatten(0,1)
        self.raw=z["raw"].flatten(0,1)
        self.ids=permutations(start,perm)
        self.logp=Normal(z["mu"].flatten(0,1),ls.exp(),validate_args=False).log_prob(self.raw).sum(1)
        self.inputs=[(idx,self.obs[idx],self.raw[idx],self.raw[idx].tanh(),self.logp[idx]) for idx in self.ids]

    def update(self,data):
        with t.no_grad():
            for p,v in zip(self.params,self.original): p.copy_(v)
            for p,v in self.moments: p.copy_(v)
            check(int(self.optimizer.state[self.ls]["step"])==32*self.u,"Adam reset")
            returns,adv,labels,done=advantages(self.z,data)
        for ids,x,a,act,lp in self.inputs:
            policy=Normal(self.actor(x),self.ls.exp(),validate_args=False)
            ratio=(policy.log_prob(a).sum(1)-lp).exp()
            loss=-t.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids]).mean()
            loss=loss+.5*(self.critic(x).flatten()-returns[ids]).square().mean()-.002*policy.entropy().sum(1).mean()
            pred=self.aux(t.cat([self.trunk(x),act],1))
            loss=loss+.30*(pred-labels[ids]).square().mean()+.25*curvature(self.actor,self.obs,ids,done,N,self.scale)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            t.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True)
            self.optimizer.step()
        with t.no_grad():
            check(all(int(self.optimizer.state[p]["step"])==32*self.u+32 for p in self.params),"Adam steps")
            v=t.nn.utils.parameters_to_vector(self.actor.parameters())-self.before
            return v.double(),self.actor(self.probe).double(),self.ls.detach().double().clone()


def distance(value,ref):
    change,mean,ls=value
    target,mu,old=ref
    d=float((change-target).square().sum())
    norm=float(target.square().sum())
    check(norm>1.e-16,"vanishing update")
    # KL(reference policy || candidate) for the unsquashed normal; same tanh transform.
    kl=(ls-old+((2*old).exp()+(mean-mu).square())/(2*(2*ls).exp())-.5).sum(1).mean()
    return dict(delta_pct=100*(d/norm)**.5,absolute=d**.5,kl=max(0.,float(kl)),relative2=d/norm)


def swaps(root,seed,u,p,trial=False):
    st.bind()
    name=key(seed,u,p)
    started=time.monotonic()
    nets=st.networks(root,seed,u)
    a=read(root,seed,u,p)
    runs=[]
    for i,start in enumerate(STARTS):
        z=block(a,i)
        replay=Replay(nets,z,block(a,(i+1)%len(STARTS)),u,start,PERMS[0])
        for axis,ref in AXES.items():
            high,low=variant(z,"H"),variant(z,axis)
            target=replay.update(variant(z,ref))
            home=random_mask(seed,u,p,start,0)
            chosen=mix(low,high,home)
            base=replay.update(chosen)
            d=distance(base,target)
            rng=np.random.default_rng(1810401+10000*seed+start+p*500+u*100)
            swap=[]
            for j in range(32):
                out=int(rng.choice(t.where(home[j])[0].numpy()))
                into=int(rng.choice(t.where(~home[j])[0].numpy()))
                alt=home.clone()
                alt[j,out]=False
                alt[j,into]=True
                newer=replay.update(mix(low,high,alt))
                after=distance(newer,target)
                gain=d["relative2"]-after["relative2"]
                scaled=gain/(d["relative2"]+after["relative2"]+1.e-16)
                swap.append(dict(tick=j,drop=out,add=into,after=after,gain=gain,scaled=scaled))
            repeat=replay.update(chosen)
            check(all(t.equal(l,r) for l,r in zip(base,repeat)),"optimizer carryover")
            runs.append(dict(start=start,axis=axis,ref=ref,home=d,swaps=swap,repeat=True))
            print(name,start,axis,round(time.monotonic()-started,2),flush=True)
            if trial: return runs
    out=dict(schema="rf.world.swap.v1",seed=seed,update=u,panel=p,source=digest(__file__),
             input=digest(root/"receipts"/(name+".json")),perm=PERMS[0],runs=runs,seconds=time.monotonic()-started)
    save(root/"swaps"/(name+".json"),out)


if __name__=="__main__":
    import argparse
    a=argparse.ArgumentParser()
    a.add_argument("root",type=Path)
    a.add_argument("seed",type=int)
    a.add_argument("update",type=int)
    a.add_argument("panel",type=int)
    a.add_argument("--trial",action="store_true")
    c=a.parse_args()
    swaps(c.root,c.seed,c.update,c.panel,c.trial)
