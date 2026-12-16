"""Fixed-input minibatch speed and equality test. No physics or training ticket.
PYTHONPATH=scripts python -B -m p08.v2_graph_bench --cuda --updates 6 --output bench.json

Only the captured loss/backward and its staging copies differ. The GPU interval
includes host gaps between launches, and does not measure kernel-only time.
"""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import inspect
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import textwrap
import time
from types import SimpleNamespace

from p08.v2_graph import BODY_SHA, UpdateGraph, require

N, ROLLOUT, EPOCHS, MINIBATCH = 512, 32, 4, 2048
WARM_UPDATES = 2


def digest(tensors):
    h=sha256()
    for t in tensors:
        a=t.detach().cpu().contiguous().numpy()
        h.update(repr((a.shape,a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def backward_fn(actor,critic,aux,logstd,optimizer,device):
    import torch
    from torch.distributions import Normal
    from p03.cmd_common import mirror_indices
    from p07.gait import train
    from p07.objectives import curvature
    src=inspect.getsource(train)
    body=src[src.index('                obs = x[ids]'):src.index('                norm = nn.utils.clip_grad_norm_')]
    require(sha256(body.encode()).hexdigest()==BODY_SHA,'changed PPO body')
    ix,sign=mirror_indices(device)
    def distribution(x):
        return Normal(actor(x),logstd.exp(),validate_args=False)
    scale=torch.tensor([.18,.32,.4]*4,device=device)
    scope=dict(torch=torch,N=N,actor=actor,critic=critic,aux=aux,trunk=actor[:-1],use_band=True,
               distribution=distribution,sim=SimpleNamespace(scale=scale),optimizer=optimizer,
               ix=ix,sign=sign,curvature=curvature)
    code=('def backward(x,a,lp,adv,values,done,labels,ids):\n'+
          textwrap.indent(textwrap.dedent(body),'    ')+
          '    return surrogate,vloss,symmetry,prediction_loss,penalty\n')
    exec(compile(code,'<p08-fixed-minibatch>','exec'),scope)
    return scope['backward']


def models(device,seed):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    def mlp(out):
        m=nn.Sequential(nn.Linear(45,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,out)).to(device)
        nn.init.orthogonal_(m[-1].weight,gain=.01 if out==12 else 1.)
        nn.init.zeros_(m[-1].bias)
        return m
    actor,critic=mlp(12),mlp(1)
    logstd=nn.Parameter(torch.full((12,),-.9,device=device))
    aux=nn.Sequential(nn.Linear(140,96),nn.ELU(),nn.Linear(96,6)).to(device)
    params=[*actor.parameters(),*critic.parameters(),logstd,*aux.parameters()]
    optimizer=torch.optim.Adam(params,lr=3.e-4,eps=1.e-5)
    backward=backward_fn(actor,critic,aux,logstd,optimizer,device)
    return actor,critic,logstd,params,optimizer,backward


def make_rollouts(device,seed):
    import torch
    from torch.distributions import Normal
    actor,critic,logstd,*_=models(device,seed)
    gen=torch.Generator(device=device).manual_seed(seed+1)
    m=N*ROLLOUT
    data=[]
    with torch.no_grad():
        for j in range(3):
            def normal(*shape):
                return torch.randn(m,*shape,device=device,generator=gen)
            x=normal(45)*.35
            p=Normal(actor(x),logstd.exp(),validate_args=False)
            a=torch.normal(p.loc,p.scale,generator=gen)
            lp=p.log_prob(a).sum(1)
            adv=normal()
            adv=(adv-adv.mean())/(adv.std()+1.e-8)
            values=critic(x).flatten()+adv
            done=(torch.arange(m,device=device)+j)%37==0
            labels=normal(6).sigmoid()
            data.append((x,a,lp,adv,values,done,labels))
    return data


def trial(data,seed,updates,graph):
    import torch
    from torch import nn
    device=data[0][0].device
    cuda=device.type=='cuda'
    actor,critic,logstd,params,opt,backward=models(device,seed)
    initial=digest(params)
    gen=torch.Generator(device=device).manual_seed(seed+2)
    controller=UpdateGraph(backward,params,'fixed',cpu_fixture=not cuda) if graph else None
    wall,events=[],[]
    metrics=[]

    for i in range(updates+WARM_UPDATES):
        x,a,lp,adv,values,done,labels=data[i%len(data)]
        if cuda:
            start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            torch.cuda.synchronize()
            start.record()
        t=time.perf_counter()
        require(torch.isfinite(values).all().item() and torch.isfinite(x).all().item()
                and torch.isfinite(labels).all().item(),'nonfinite rollout')
        if graph:
            controller.load(i+1,x,a,lp,adv,values,done,labels)
        for _ in range(EPOCHS):
            for ids in torch.randperm(len(x),generator=gen,device=device).split(MINIBATCH):
                outputs=controller(ids) if graph else backward(x,a,lp,adv,values,done,labels,ids)
                norm=nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
        if cuda:
            end.record()
            torch.cuda.synchronize()
        wall.append(time.perf_counter()-t)
        if cuda:events.append(start.elapsed_time(end)/1000.)
        # Verify actual updates and metrics outside the timed region.
        last=torch.stack([v.detach() for v in (*outputs,norm)])
        require(bool(torch.isfinite(last).all()),'nonfinite metrics')
        require(all(int(opt.state[p]['step'])==32*(i+1) for p in params),'missing Adam step')
        metrics.append(last)
    states=[opt.state[p][k] for p in params for k in ('step','exp_avg','exp_avg_sq')]
    signature=dict(initial=initial,weights=digest(params),last_grads=digest(p.grad for p in params),
                   adam=digest(states),rng=digest([gen.get_state()]),metrics=digest(metrics))
    require(initial!=signature['weights'],'frozen parameters')
    require(all(torch.isfinite(p).all().item()for p in params+states),'nonfinite weights or Adam')
    def times(rows):
        steady=rows[WARM_UPDATES:]
        return dict(warm_s=rows[:WARM_UPDATES],steady_s=steady,median_s=median(steady),mean_s=mean(steady),
                    optimizer_steps_per_s=32/mean(steady))
    result=dict(mode=('graph' if cuda else 'staged_cpu') if graph else 'eager',wall=times(wall),
                gpu=times(events) if cuda else None,signature=signature,
                controller=controller.stats() if graph else None)
    if graph:
        require(result['controller']['optimizer_steps']==(WARM_UPDATES+updates)*32,'graph step count')
    return result


def benchmark(cuda=False,updates=6,seed=8460):
    if not cuda:os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    require(updates>=1 and updates<=128,'measurement rounds')
    torch.set_num_threads(1)
    device='cuda' if cuda else 'cpu'
    ctx=torch.cuda.stream(torch.cuda.Stream()) if cuda else nullcontext()
    with ctx:
        data=make_rollouts(device,seed)
        inputs=digest(t for sample in data for t in sample)
        rows=[trial(data,seed,updates,captured) for captured in (False,True,True,False)]
        require(digest(t for sample in data for t in sample)==inputs,'input mutation')
    diffs=[[k for k,v in r['signature'].items()if rows[0]['signature'][k]!=v]for r in rows]
    def speed(key):
        old=[rows[j][key]['mean_s'] for j in (0,3)]
        new=[rows[j][key]['mean_s'] for j in (1,2)]
        require(all(math.isfinite(v)and v>0 for v in old+new),'invalid duration')
        return dict(original=old,candidate=new,ratio=mean(old)/mean(new),
                    by_pair=[x/y for x,y in zip(old,new)])
    return dict(device=torch.cuda.get_device_name() if cuda else 'cpu',torch=str(torch.__version__),
                seed=seed,loss_sha256=BODY_SHA,inputs=inputs,updates=updates,warmup=WARM_UPDATES,
                exact=not any(diffs),differences=diffs,rows=rows,wall=speed('wall'),
                gpu=speed('gpu') if cuda else None,
                scope='Synthetic 512x32 inputs. Policy update only, including copies, clipping, Adam, synchronization. '
                      'A/B/B/A sequence. No simulation, W61 training or deployment. CPU exercises staging only.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cuda',action='store_true')
    p.add_argument('--updates',type=int,default=6)
    p.add_argument('--seed',type=int,default=8460)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    d=benchmark(args.cuda,args.updates,args.seed)
    if args.output:
        with args.output.open('x',encoding='utf-8')as f:
            json.dump(d,f,allow_nan=False,indent=2)
    print(json.dumps({k:v for k,v in d.items()if k!='rows'},allow_nan=False))
    if not d['exact']:raise SystemExit(2)
