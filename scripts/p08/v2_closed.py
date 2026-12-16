"""P08 frozen-policy closed-loop transfer. No training, no writes.
A and A2 run independent 512-world plants per actor. B runs 2 x 512 at once.
Only the first 384 commands of each lane count. E12 now, identity, keep_avg.
"""
from pathlib import Path
import gc, hashlib, json, os, time
import numpy as np

SHA = dict(coupled='4eee09d183298b89e9e1b0068e19bbb6e7c44fe2e7aaad146e7706684fb6bd78',
           peak='2fc29f0b93d88a031514fbee7531c829f3b7e0ebf81f0dcd529f7432a7addd0f')
N, UNIQUE, T = 512, 384, 600
# Diagnostic budgets, not a replacement of E12's per-world thresholds.
LIMIT = dict(strict=3, settled=3, before=3, speed=3, progress=3, position=3,
             exchange=3, full=1, fall=1, joint_limit=0, nonfinite=0)
def need(v,msg):
    if not v:raise ValueError(msg)

def arrays(plan):
    take=np.arange(N)%UNIQUE
    out={k:plan[k][take] for k in ('stop','restart','phases','vy0','yaw0')}
    for k in ('request','omega','cue','bias','down_N'):
        out[k]=plan[k][:,take]
    need(all(np.array_equal(out[k][:,:384],plan[k]) and np.array_equal(out[k][:,384:],plan[k][:,:128])
             for k in ('request','omega','cue','bias','down_N')) and not out['yaw0'].any(),'E12 inputs')
    return out

def score(plan,q0,xy,vel,fz,first,reason,warnings):
    from p03.e11_signal import panel_metrics
    from p04.e12_score import exchanges
    need(xy.shape==vel.shape==(6000,384,2) and fz.shape==(6000,384,4),'E12 trace dimensions')
    need(np.array_equal(first==T,reason==0) and ((first>=0)&(first<=T)).all(),'failure mask')
    ids=np.flatnonzero(plan['stop']>=0)
    need(np.array_equal(ids,np.arange(64,384)),'E12 stop cases')
    x=dict(plan,vel=vel[9::10],pose=xy[9::10],first=first,reason=reason,warning=warnings)
    _,m=panel_metrics(x,ids,first[ids]==T,vel)
    out=dict(full=first==T,fall=(reason&1)!=0,joint_limit=(reason&2)!=0,nonfinite=(reason&4)!=0,
             first=first,reason=reason,
             warning=((warnings!=0)&(np.arange(T)[:,None]<=first[None,:])).sum(0),
             before=m['before'],settled=m['dense_settled'],speed=m['speed'],progress=m['progress'])
    for k in ('position','exchange'):
        out[k]=np.zeros(len(ids),bool)
    out['swaps']=np.full(len(ids),-1,dtype=int)
    out['stop_peak_mps']=np.full(len(ids),np.nan)
    out['restart_margin_mps']=np.full(len(ids),np.nan)
    out['progress_m']=np.full((len(ids),2),np.nan)
    theta=np.cumsum(.02*plan['omega'],axis=0)
    heading=np.stack([np.cos(theta),np.sin(theta)],axis=2)
    endv=vel[9::10]
    fwd=heading[:,:,0]*endv[:,:,0]+heading[:,:,1]*endv[:,:,1]
    # Same 500 Hz increments and decision-endpoint headings as e11_work.
    for l,j in enumerate(ids):
        a,b=int(plan['stop'][j]),int(plan['restart'][j])
        if first[j]>=b:
            out['stop_peak_mps'][l]=float(np.linalg.norm(vel[10*b-101:10*b,j],axis=1).max())
        if first[j]>=b+50:
            out['swaps'][l]=exchanges(fz[b*10:b*10+500,j].astype(float))[0]
            out['exchange'][l]=out['swaps'][l]>0
        if first[j]<T:continue
        # A nonnegative best worst-point margin is the exact 11/75 speed event.
        margin=fwd[b:b+75,j]-.8*plan['request'][b:b+75,j]
        out['restart_margin_mps'][l]=np.lib.stride_tricks.sliding_window_view(margin,11).min(-1).max()
        need((out['restart_margin_mps'][l]>=0)==out['speed'][l],'restart margin')
        ok=True
        for index,lo in enumerate((a-50,b)):
            hi=lo+50
            dx=np.diff(xy[10*lo-1:10*hi,j].astype(float),axis=0)
            axis=np.repeat(heading[lo:hi,j],10,axis=0)
            dist=(dx*axis).sum(1).sum()
            out['progress_m'][l,index]=dist
            ok &= dist>=.5*(.02*plan['request'][lo:hi,j].sum())
        out['position'][l]=ok
    out['strict']=m['dense_joint']&out['position']&out['exchange']
    return out

def compact(row):
    def nullable(x):
        if isinstance(x,list):return [nullable(v) for v in x]
        return None if isinstance(x,float) and not np.isfinite(x) else x
    return {k:nullable(v.tolist()) for k,v in row.items()}

def diff(a,b):
    result={}
    for k in LIMIT:
        # Full, falls and invalid include the 64 no-stop controls.
        x,y=a[k],b[k];off=0 if len(x)==UNIQUE else 64
        errors=(x!=y)
        result[k]=dict(n=len(x),changed=int(errors.sum()),a=int(x.sum()),b=int(y.sum()),
             gained=(np.flatnonzero(~x&y)+off).tolist(),lost=(np.flatnonzero(x&~y)+off).tolist(),
             max_group_flips=int(errors.reshape(-1,64).sum(1).max()))
    result['warning']=dict(a=int(a['warning'].sum()),b=int(b['warning'].sum()),
                          differing_worlds=int((a['warning']!=b['warning']).sum()))
    result['end_clock_changes']=int((a['first']!=b['first']).sum())
    result['swap_count_changes']=int((a['swaps']!=b['swaps']).sum())
    for k in ('stop_peak_mps','restart_margin_mps','progress_m'):
        dv=b[k]-a[k];z=dv[np.isfinite(dv)]
        result[k]=dict(observed=int(len(z)),mean=float(z.mean()) if len(z)else None,
            mae=float(abs(z).mean()) if len(z)else None,
            max_abs=float(abs(z).max()) if len(z)else None)
    return result

def compare(a,r,b):
    aa=diff(a,r);ab=diff(a,b);rb=diff(r,b);fail=[]
    for label,x in [('AA',aa),('AB',ab),('A2B',rb)]:
        for k,cap in LIMIT.items():
            # AA is itself subject to the same absolute limits. No cancellation
            # of lost and gained cases, and no offset between the two policies.
            h=x[k]
            if h['changed']>min(cap,aa[k]['changed']+1) or h['max_group_flips']>2:
                fail.append(label+'.'+k)
        if abs(x['strict']['b']-x['strict']['a'])>2:fail.append(label+'.net_strict')
    if any(u['nonfinite'].any() or u['joint_limit'].any() for u in (a,r,b)):fail.append('unsafe_endpoint')
    return dict(passed=not fail,violations=fail,aa=aa,ab=ab,a2b=rb,
                cases={k:compact(x)for k,x in zip(('a','repeat','batch'),(a,r,b))})

def rollout(plan,models):
    import torch
    from p03.cmd_common import Plant,net,DT,PHASE,observation,digest,check_job
    from p04.e12_eval import NOW_HASH
    from p07.objectives import Trace
    cfg=check_job('track',7321)
    setup=time.perf_counter()
    size=N*len(models)
    sim=Plant(size,cfg)
    class Dense(Trace):
        def __init__(self,plant):
            super().__init__(plant)
            self.qxy=torch.empty_like(self.xy)
        def capture_launch(self,graph):
            super().capture_launch(graph)
            self.qxy[(self.i-1)%10].copy_(self.sim.q[:,:2])
    sim.wp=Dense(sim)
    actors=[]
    for weights in models:
        actor=net(12);actor.load_state_dict(weights,strict=True);actors.append(actor.eval())
    def tensor(x):
        return torch.as_tensor(x,dtype=torch.float32,device='cuda')
    p=arrays(plan)
    sim.reset(torch.ones(size,dtype=torch.bool,device='cuda'))
    sim.v[:,1]+=tensor(p['vy0']).repeat(len(models))
    for lane in range(len(models)):
        sl=slice(lane*N,lane*N+UNIQUE)
        need(digest(sim.q[sl],sim.v[sl],*(plan[k]for k in ('request','phases','omega','down_N','bias','cue')))
             ==NOW_HASH,'E12 frozen input hash')
    q0=sim.q[:UNIQUE,:2].cpu().numpy().copy()
    phase=tensor(p['phases']).repeat(len(models))
    cmd=tensor(np.stack([p[k]for k in ('request','omega','cue')],axis=2)).repeat(1,len(models),1)
    bias=tensor(p['bias']).repeat(1,len(models))
    down=tensor(p['down_N']).repeat(1,len(models))
    gyro=torch.zeros(size,device='cuda')
    last=torch.zeros((size,12),device='cuda')
    previous=sim.v[:,3:6].clone()
    first=torch.full((size,),T,device='cuda',dtype=torch.long)
    reason=torch.zeros(size,device='cuda',dtype=torch.int32)
    warnings=torch.empty((T,size),device='cuda',dtype=torch.int32)
    # Total extra dense trace memory at 1,024 worlds is 187.5 MiB. No files.
    xy=torch.empty((T*10,size,2),device='cuda')
    vel=torch.empty_like(xy)
    fz=torch.empty((T*10,size,4),device='cuda')
    controls=[]
    sim.wp.synchronize()
    begin=time.perf_counter()
    with torch.no_grad():
        for j in range(T):
            feedback=.5*(sim.v[:,3:6]+previous)
            obs=observation(sim.q[:,7:]-sim.neutral,sim.v[:,6:],feedback,gyro,last,cmd[j],phase,'track')
            previous.copy_(sim.v[:,3:6])
            action=torch.cat([act(obs[l*N:(l+1)*N]).tanh()for l,act in enumerate(actors)],0)
            if not j:controls=action.cpu().numpy()
            _,fall,limit,bad,flags=sim.step(action,bias[j],down[j])
            gyro+=DT*(sim.v[:,5]-cmd[j,:,1])
            last.copy_(action)
            sl=slice(j*10,(j+1)*10)
            xy[sl].copy_(sim.wp.qxy);vel[sl].copy_(sim.wp.xy);fz[sl].copy_(sim.wp.tr)
            warnings[j]=flags
            phase+=PHASE
            failed=fall|limit|bad
            hit=(first==T)&failed
            first[hit]=j
            reason[hit]=(fall.int()+2*limit.int()+4*bad.int())[hit]
            if bool(failed.any()):
                sim.reset(failed)
                previous[failed]=sim.v[failed,3:6]
                gyro[failed]=0.;last[failed]=0.
    sim.wp.synchronize()
    end=time.perf_counter()
    need(sim.wp.i==T*10,'feedback clock')
    scores=[]
    for lane in range(len(models)):
        sl=slice(lane*N,lane*N+UNIQUE)
        def cpu(t):return t[:,sl].contiguous().cpu().numpy()
        dense=[cpu(t)for t in (xy,vel,fz)]
        need(all(np.isfinite(t).all()for t in dense),'nonfinite trajectory')
        out=score(plan,q0,*dense,first[sl].cpu().numpy(),reason[sl].cpu().numpy(),cpu(warnings))
        scores.append(out)
        del dense
    return scores,dict(worlds=size,setup_s=begin-setup,physics_s=end-begin,
                       scoring_s=time.perf_counter()-end,physics_steps=size*T*100,
                       first_actions=[digest(controls[l*N:(l+1)*N])for l in range(len(models))])

def run(paths,*,seed=8011,expected=None,swap=False):
    """Two checkpoint paths, ordered [coupled,peak], or a dict by policy name."""
    import torch
    from p04.e12_eval import schedule,NOW_HASH
    from p02x.rigid_train import qualification
    need(os.getenv('CODEX_HOOK')=='0' and os.getenv('W61_SLOTS') and qualification()['passed'],'leased qualified run')
    torch.set_num_threads(1)
    if isinstance(paths,dict):paths=[paths[k]for k in SHA]
    need(len(paths)==2,'two paths required')
    need(seed in (8011,8012),'unknown closed-loop cohort')
    if seed==8011:expected=SHA
    need(list(expected)==list(SHA),'frozen policy names')
    states=[]
    for k,path in zip(SHA,paths):
        p=Path(path)
        need(p.is_absolute() and hashlib.sha256(p.read_bytes()).hexdigest()==expected[k],'frozen checkpoint '+k)
        state=torch.load(p,map_location='cpu',weights_only=True)
        need(state['seed']==seed and state['update']==512 and state['arm']=='keep_avg'
             and state['treatment']=='coupled' and state['protocol']['P08_treatment']==k,'policy identity')
        states.append(state['actor'])
    plan=schedule('now')
    reference=[[],[]];timings=[]
    for phase in ('a','repeat'):
        for i in range(2):
            data,t=rollout(plan,[states[i]])
            reference[i].append(data[0])
            timings.append(dict(t,arm=list(SHA)[i],phase=phase))
            gc.collect()
    merged,t=rollout(plan,states[::-1] if swap else states)
    if swap:
        merged.reverse()
        t['first_actions'].reverse()
    t['lane_order']=list(SHA)[::-1] if swap else list(SHA)
    timings.append(dict(t,arm=list(SHA),phase='batch'))
    results={k:compare(*reference[i],merged[i]) for i,k in enumerate(SHA)}
    for i,k in enumerate(SHA):
        if len({timings[n]['first_actions'][0]for n in (i,i+2)}|{t['first_actions'][i]})!=1:
            results[k]['violations'].append('first_action')
            results[k]['passed']=False
    summary=dict(passed=all(v['passed']for v in results.values()),models=results,clocks=timings,
        weights=expected,seed=seed,matrix=NOW_HASH,limits=LIMIT,unique_per_actor=384,stop_cases=320,padding_ignored=128,
        scope='Frozen actors, identical 12 s now commands, zero updates. Counts are per actor. No padding credit.',
        interpretation='Diagnostic limits: at most three flips out of 320 per stop endpoint, two per 64-case stratum and two net strict; at most one of 384 falls or full outcomes. No joint-limit/nonfinite terminations. AB and A2B may exceed AA by at most one case within those limits. Timings are not training speedups.')
    json.dumps(summary,allow_nan=False)
    return summary
