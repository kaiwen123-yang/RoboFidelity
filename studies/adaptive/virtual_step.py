"""Single hypothetical Adam displacement from a fixed checkpoint. No weights updated or written."""
from pathlib import Path
import os,json,sys
import numpy as np
import torch as t
from torch.distributions import Normal
from torch.nn.utils import parameters_to_vector as pv
from collect import mode,nets,ck
from p07.objectives import curvature
from p03.e11_signal import TH
root=Path(sys.argv[1])
def read(name):
    with np.load(root/('sensitivity_'+name+'.npz')) as f:
        return {k:t.from_numpy(f[k])for k in f.files}
both=[read('sync'),read('check')]
z,panel=both if mode=='coupled' else both[::-1]
actor,critic,aux,ls=nets()
ls=ls.clone().requires_grad_(True)
params=[*actor.parameters(),*critic.parameters(),ls,*aux.parameters()]
opt=t.load(ck,map_location='cpu',weights_only=True)['optimizer']
group=opt['param_groups'][0]
assert len(params)==17 and group['params']==list(range(17)) and not group['weight_decay'] and not group['amsgrad']
for j,p in enumerate(params):assert p.shape==opt['state'][j]['exp_avg'].shape and int(opt['state'][j]['step'])==16384
m=pv([opt['state'][j]['exp_avg'] for j in range(17)]).double()
v=pv([opt['state'][j]['exp_avg_sq'] for j in range(17)]).double()
n=sum(p.numel()for p in actor.parameters())
s=n+sum(p.numel()for p in critic.parameters())
T=320
raw=z['raw'][:,16:];o=z['obs'][:,16:]
scale=t.tensor([.18,.32,.4]*4)
with t.no_grad():
    h=actor[:-1](o)
    g=((raw-actor(o))/ls.exp().square()).unsqueeze(3)*t.cat([h,t.ones_like(h[:,:,:1])],2).unsqueeze(2)
    e=g.flatten(2).clone()
    for j in range(T):
        if j%32:e[j]+=.99*.95*e[j-1]
    strength=e.norm(dim=2)
    u=z['obs']
    f=t.cat([z['kin'][:,:,:,0].float().clamp(-.01,.05)/.015,z['kin'][:,:,:,1].float().clamp(-2,2),
        z['prev_force'].clamp(0,450)/50,z['hist_mean']/50,z['hist_min']/50,
        z['held'][:,:,None]/101,z['stop'][:,:,None],z['last_sign'][:,:,None].float(),z['speed0'][:,:,None]*4,
        u[:,:,42:44],(z['raw'].tanh()-u[:,:,28:40]),u[:,:,:12],z['cue'][:,:,None]],2)
    X=f[:,:16].flatten(0,1);Y=f[:,16:].flatten(0,1)
    ids=t.cat([t.cdist(y,X).topk(32,largest=False,sorted=True).indices for y in Y.split(256)])
    def pred(d):return d[:,:16].flatten()[ids].mean(1).reshape(T,16)
    def sel(d):
        return t.zeros_like(d,dtype=t.bool).scatter_(1,t.argsort(d,dim=1,descending=True,stable=True)[:,:4],True)
    td={k:z[k+'r']+.99*z[k+'boot']-z['old'] for k in 'LHFQ' if k+'r' in z}
    shift=pred((td['H']-td['L']).abs())
    masks={'score':sel(shift*strength),'td':sel(shift),'velocity':sel(pred((z['Lv']-z['Hv']).norm(dim=2)))}
    gn=t.Generator().manual_seed(228518)
    for i in range(32):masks[f'rnd{i}']=sel(t.rand(T,16,generator=gn))
    probe=panel['obs'][:,16:].flatten(0,1)[::5]
def step(i,err,y):
    x=o[i:i+32].flatten(0,1);a=raw[i:i+32].flatten(0,1)
    b=err[i:i+32].clone()
    for j in range(30,-1,-1):b[j]+=.99*.95*b[j+1]
    ret=(b+z['old'][i:i+32,16:]).flatten()
    b=(b-b.mean())/(b.std()+1e-8)
    pol=Normal(actor(x),ls.exp())
    l=pol.log_prob(a).sum(1)
    loss=-((l-l.detach()).exp()*b.flatten()).mean()
    loss+=.5*(critic(x).flatten()-ret).square().mean()-.002*pol.entropy().sum(1).mean()
    loss+=.30*(aux(t.cat([actor[:-1](x),a.tanh()],1))-y[i:i+32].flatten(0,1)).square().mean()
    loss+=.25*curvature(actor,x,t.arange(len(x)),t.zeros(len(x),dtype=t.bool),16,scale)
    grad=pv(t.autograd.grad(loss,params))
    g=grad.double()*min(1.,1./(grad.norm().item()+1.e-6))
    b1,b2=group['betas']
    dm=(m*b1+(1-b1)*g)/(1-b1**16385)
    dv=(v*b2+(1-b2)*g.square())/(1-b2**16385)
    dx=-group['lr']*dm/(dv.sqrt()+group['eps'])
    with t.no_grad():
        offset=0;weights={}
        for name,w in actor.named_parameters():
            weights[name]=w+dx[offset:offset+w.numel()].reshape_as(w).float()
            offset+=w.numel()
        mu=t.func.functional_call(actor,weights,(probe,)).double()
        std=(ls.double()+dx[s:s+12]).exp()
    return grad[:n].double(),dx[:n],mu,std
def measure(a,b):
    g,x,mu,sd=a; G,X,MU,SD=b
    kl=t.log(sd/SD)+(SD.square()+(MU-mu).square())/(2*sd.square())-.5
    return [float((g-G).norm()/G.norm()),float((x-X).norm()/X.norm()),float(t.dot(x,X)/(x.norm()*X.norm())),float(kl.sum(1).mean())]
blocks=[]
for i in range(0,T,32):
    runs={k:step(i,q[:,16:],z[k+'lab'][:,16:]) for k,q in td.items()}
    for k,mask in masks.items():
        runs[k]=step(i,t.where(mask,td['H'][:,16:],td['L'][:,16:]),t.where(mask[...,None],z['Hlab'][:,16:],z['Llab'][:,16:]))
    blocks.append({r:{k:measure(a,runs[r]) for k,a in runs.items()}for r in ('H','Q' if mode=='coupled' else 'F')})
summary={}
for r in blocks[0]:
    summary[r]={k:np.median([b[r][k]for b in blocks],axis=0).tolist()for k in blocks[0][r] if not k.startswith('rnd')}
    summary[r]['random']=np.median([np.median([b[r][f'rnd{i}']for b in blocks],axis=0)for i in range(32)],axis=0).tolist()
    print(r,{k:tuple(round(y,7) for y in v) for k,v in summary[r].items()})
report=dict(mode=mode,columns=['gradient_relative','actor_step_relative','actor_step_cos','KL(reference||test) nats on other panel'],probe_n=len(probe),summary=summary,
    blocks=[{r:{k:y for k,y in rr.items()if not k.startswith('rnd')}for r,rr in b.items()}for b in blocks])
Path('virtual_'+mode+'.json').write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')
