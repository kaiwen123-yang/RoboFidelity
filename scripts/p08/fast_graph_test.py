"""Physics equivalence probe for the P08 whole-action graph, never a training job.

Run under a dedicated benchmark lease on D57:
python -B -m p08.fast_graph_test --worlds 512 1024 --steps 96 --output <new.json>
A/A and A/B use the same fresh world order, controls, and asynchronous resets.
No scores or training data are substituted. Throughput here is physics-only.
"""
from pathlib import Path
import argparse,gc,hashlib,json,os,time
import numpy as np
from p08.fast_graph import install,require


def values(n,steps,seed):
    rng=np.random.default_rng([seed,n])
    phase=np.arange(steps,dtype=np.float32)[:,None,None]*.27
    amp=rng.uniform(.025,.09,(1,n,12)).astype('f4')
    offset=rng.uniform(-np.pi,np.pi,(1,n,12)).astype('f4')
    action=amp*np.cos(phase+offset)
    # Nonstationary bias, loads, and disjoint world subsets. Perturb every lane.
    i=np.arange(n)
    bias=(.012*np.sin(.39*np.arange(steps)[:,None]+i)).astype('f4')
    down=(5.+4.*np.cos(.15*np.arange(steps)[:,None]+.07*i)).astype('f4')
    reset=np.zeros((steps,n),dtype=bool)
    reset[1,i%11==0]=True
    reset[steps//2,i%3==1]=True
    reset[steps-2,i%7==2]=True
    return action,bias,down,reset


def rollout(params,cfg,graph):
    import torch
    from p03.cmd_common import Plant
    from p07.objectives import Trace,Rewards
    from p06.support import Evidence
    n=params[0].shape[1]
    start=time.perf_counter()
    sim=Plant(n,cfg)
    sim.wp=Trace(sim)
    tr=sim.wp
    hook=install(sim) if graph else None
    action,bias,down,reset=[torch.as_tensor(v,device='cuda')for v in params]
    history=Evidence(n,'cuda')
    shaping=Rewards(n,'cuda')
    tick=tr.wp.to_torch(sim.data.time).reshape(n)
    stream=torch.cuda.current_stream()
    frames=[]
    stream.synchronize()
    init_s=time.perf_counter()-start
    begin=time.perf_counter()
    with torch.no_grad():
        for j in range(len(action)):
            if j==2:
                stream.synchronize()
                steady=time.perf_counter()
            if params[-1][j].any():
                m=reset[j]
                q,v=sim.q[~m].clone(),sim.v[~m].clone()
                sim.reset(m)
                history.reset(m)
                shaping.reset(m)
                require(torch.equal(q,sim.q[~m]) and torch.equal(v,sim.v[~m]),'neighbor reset')
                require(bool((tick[m]==0).all()),'reset time')
            up,fall,bad,invalid,warn=sim.step(action[j],bias[j],down[j])
            require(tr.i==(j+1)*10 and not bool(invalid.any()),'clock/invalid state')
            stopped=((torch.arange(n,device='cuda')//4+j//13)%2)==0
            lab,quality,swap,support=history.read(tr.tr,~stopped)
            bonus,lock=shaping.compute(stopped,tr.xy,swap,fall|bad)
            frames.append(dict(q=sim.q.clone(),v=sim.v.clone(),u=sim.u.clone(),tick=tick.clone(),
                fz=tr.tr.clone(),xy=tr.xy.clone(),warn=warn,fall=fall,bad=bad,up=up,
                label=lab,quality=quality,swap=swap,support=support,bonus=bonus,
                locked=lock,held=shaping.held.clone()))
    stream.synchronize()
    end=time.perf_counter()
    stats=dict(init_s=init_s,cold_s=end-begin,steady_s=end-steady,
        decisions_s=(len(action)-2)*n/(end-steady),ticks=tr.i,
        graph=hook.stats() if hook else None)
    if hook:
        require(stats['graph']['replays']==len(action)-1,'replay count')
    obs={k:torch.stack([v[k] for v in frames]).cpu().numpy() for k in frames[0]}
    for k,v in obs.items():
        require(np.isfinite(v).all(),'nonfinite '+k)
    require(float(obs['fz'].max())>1. and np.any(obs['xy']!=0),'empty trace')
    return obs,stats


def compare(a,b):
    result={}
    for k,x in a.items():
        y=b[k]
        require(x.shape==y.shape and x.dtype==y.dtype,'shape or dtype')
        diff=x.astype('f8')-y
        neq=(x!=y)
        first=np.flatnonzero(neq.reshape(len(x),-1).any(1))
        result[k]=dict(max_abs=float(np.abs(diff).max()),rms=float(np.sqrt((diff*diff).mean())),
                       changed=int(neq.sum()),first_action=int(first[0]) if len(first) else None)
    for label,maker in [('contact',lambda x:x['fz']>=14.917486248),
                         ('unloaded',lambda x:x['fz']<1.),
                         ('quiet',lambda x:(x['xy']**2).sum(-1)<=.05**2)]:
        result[label]=dict(changed=int((maker(a)!=maker(b)).sum()))
    return result


def run(n,steps=96,seed=8011):
    from p03.cmd_common import check_job
    import torch
    cfg=check_job('track',7321)
    require(steps>=8 and n>=8,'probe size')
    params=values(n,steps,seed)
    torch.set_num_threads(1)
    modes=('native','graph','repeat_native')
    walls={};measures={}
    for mode in modes:
        obs,walls[mode]=rollout(params,cfg,mode=='graph')
        if mode=='native':
            ref=obs
        else:
            measures['ab' if mode=='graph' else 'aa']=compare(ref,obs)
        del obs
        gc.collect()
    aa,ab=measures['aa'],measures['ab']
    # Report both exact equality and an A/A floor. Any new discrete discrepancy
    # or a greater continuous error holds the fast path for independent review.
    exact=all(v['changed']==0 for v in ab.values())
    violations=[]
    for k,y in ab.items():
        if k in ('u','tick','warn','fall','bad','swap','support','locked','held','contact','unloaded','quiet'):
            if y['changed']:violations.append(k)
        elif y['max_abs']>aa[k]['max_abs'] or y['rms']>aa[k]['rms']:
            violations.append(k)
    ref_s=.5*(walls['native']['steady_s']+walls['repeat_native']['steady_s'])
    return dict(worlds=n,steps=steps,seed=seed,cases_reset=int(params[-1].sum()),
        inputs=hashlib.sha256(b''.join(x.tobytes() for x in params)).hexdigest(),
        timings=walls,comparisons=measures,exact=exact,passed=not violations,violations=violations,
        steady_speedup=ref_s/walls['graph']['steady_s'],
        scope='Warm physics and 500 Hz labels, not end-to-end PPO. Allocation and first capture reported separately.')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--worlds',type=int,nargs='+',default=[512,1024])
    p.add_argument('--steps',type=int,default=96)
    p.add_argument('--seed',type=int,default=8011)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    require(os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0','dedicated lease')
    results=[]
    for n in a.worlds:
        result=run(n,a.steps,a.seed)
        results.append(result)
        print(json.dumps({k:v for k,v in result.items() if k!='comparisons'},allow_nan=False),flush=True)
    summary=dict(trials=results,passed=all(q['passed']for q in results))
    if a.output:
        with a.output.open('x',encoding='utf8')as f:json.dump(summary,f,allow_nan=False)
    else:print(json.dumps(summary,allow_nan=False))
    if not summary['passed']:raise SystemExit(2)


if __name__=='__main__':main()
