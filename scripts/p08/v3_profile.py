"""Read-only local timing for the pinned Go2 physics and PPO process.
CUPTI windows are disjoint from end-to-end clock measurements.
"""
from pathlib import Path
import hashlib,inspect,statistics,time,re
from collections import Counter
from unittest.mock import patch
import torch
from p07.common import check
from p08.fast_graph_test import values

def local():
    from p08.v3_scope import require_lab
    require_lab()

def kernel_name(s):
    return re.sub('_[0-9a-f]{8}_cuda_kernel_forward$','',s).split('__locals__')[0]

def kernels(sim,launch):
    # A complete 10-substep graph, without trace reads or unrelated PPO ops.
    from p02x.gpu import wp
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        launch(sim.graph)
        torch.cuda.synchronize()
    rows=[(kernel_name(e.name),e.time_range.elapsed_us()) for e in prof.events()
          if e.device_type==torch.autograd.DeviceType.CUDA]
    check(sum(k=='_kinematics_branch' for k,_ in rows)==10,'CUPTI coverage')
    totals=Counter();counts=Counter();groups=Counter()
    stage='position'
    for k,us in rows:
        if k=='_kinematics_branch':stage='position'
        elif k=='_nxn_broadphase':stage='collision'
        elif k=='_zero_constraint_counts':stage='assembly'
        elif k=='_transmission':stage='smooth'
        elif k=='_solve_init_dof':stage='solver'
        elif k=='_compute_damping_deriv':stage='integration'
        totals[k]+=us;counts[k]+=1;groups[stage]+=us
    return dict(kernel_us=totals,launches=counts,stages_us=groups)

def physics(n,steps=44,seed=8401,profile=True):
    local()
    from p03.cmd_common import Plant,check_job
    from p07.objectives import Trace
    from p02x.gpu import wp
    sim=Plant(n,check_job('track',7321));sim.wp=Trace(sim)
    # Separate repeated 512-world slices from the question of launch width.
    a,b,d,_=values(512,steps,seed)
    check(n%512==0,'lane width')
    acts,bias,down=[torch.as_tensor(x,device='cuda').repeat(
        *([1,n//512]+[1]*(x.ndim-2)))for x in (a,b,d)]
    results=[];taps=[]
    from_t=wp.to_torch
    nit=from_t(sim.data.solver_niter)
    for phase in range(2 if profile else 1):
        sim.reset(torch.ones(n,dtype=torch.bool,device='cuda'))
        torch.cuda.synchronize()
        if phase==0:
            start=time.perf_counter()
            for i in range(steps):
                if i==4:
                    torch.cuda.synchronize();tick=time.perf_counter()
                sim.step(acts[i],bias[i],down[i])
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-tick
            total=time.perf_counter()-start
            check(sim.wp.i==steps*10,'unchanged feedback count')
            continue
        # Use a separate trajectory for instrumentation. Profile only its first cell.
        for i in range(steps):
            if i in (1,6,12,17,24,29,34,39):
                launch=wp.capture_launch
                def sample(graph):
                    if sim.wp.i%10:return launch(graph)
                    x=kernels(sim,launch)
                    x['phase_action']=i
                    taps.append(x)
                with patch.object(wp,'capture_launch',sample):
                    sim.step(acts[i],bias[i],down[i])
            else:
                sim.step(acts[i],bias[i],down[i])
            results.append(torch.stack([nit.float().mean(),nit.float().amax(),
                       from_t(sim.data.nefc).float().mean(),from_t(sim.data.nefc).float().amax(),
                       from_t(sim.data.nacon).float()[0]/n,sim.warning.ne(0).sum().float()]))
    stats=torch.stack(results).cpu().tolist() if results else []
    return dict(n=n,actions=steps,steady_actions=steps-4,steady_s=elapsed,total_s=total,
                decisions_s=n*(steps-4)/elapsed,action_s=elapsed/(steps-4),taps=taps,
                taps_note='CUPTI instruments the first cell of selected actions on a separate run.',
                endpoint_columns=['mean_niter','max_niter','mean_constraints','max_constraints',
                                  'contacts_per_world','warnings'],endpoints=stats)

def ppo(path,seed=8133):
    local()
    from p07 import gait
    from p08 import train
    from p02x.gpu import wp
    from p08.v2_graph import PINS
    source=inspect.getsource(gait.train)
    check(hashlib.sha256(source.encode()).hexdigest()==PINS[('p07.gait','train')],'trainer version')
    tags=[('        transitions = [];','start'),('                cmd = command(plan,clock)','policy'),
          ('                up,fall,bad,invalid,warn = sim.step','plant'),
          ('                check(not bool(invalid.any())','reward'),
          ('            adv = torch.zeros_like(heading)','gae'),
          ("        for _ in range(cfg['epochs']):",'ppo'),
          ('        sim.wp.synchronize()','statistics'),('        print(json.dumps(row','end')]
    for needle,key in tags:
        check(source.count(needle)==1,'timing marker '+key)
        space=needle[:len(needle)-len(needle.lstrip())]
        source=source.replace(needle,space+"_mark('"+key+"',update)\n"+needle)
    points=[];cells=[]
    def event():
        e=torch.cuda.Event(enable_timing=True)
        e.record()
        return e
    def mark(key,update):points.append((update,key,event()))
    orig=wp.capture_launch
    def timed(*a,**kw):
        begin=event();orig(*a,**kw)
        cells.append((points[-1][0],begin,event()))
    ns=dict(gait.__dict__,_mark=mark)
    # train.train assigns configuration and the reward class just before
    # calling gait.train; use its live globals, with no permanent bindings.
    def profile(*args):
        ns.update(gait.__dict__)
        exec(compile(source,'<p08-ppo-clock>','exec'),ns)
        return ns['train'](*args)
    path=Path(path);path.mkdir()
    with patch.object(gait,'train',profile),patch.object(wp,'capture_launch',timed):
        row=train.train(path,'local-check-only','probe','coupled',seed)
    torch.cuda.synchronize()
    check(len(cells)==2560 and row['optimizer_steps']==256,'profile clocks')
    timings=[]
    for i in range(1,9):
        e=[(k,t)for u,k,t in points if u==i]
        parts=Counter()
        for (k,t),(_,nxt) in zip(e,e[1:]):parts[k]+=t.elapsed_time(nxt)
        raw=sum(a.elapsed_time(b) for u,a,b in cells if u==i)
        parts['feedback_and_plant_overhead']=parts.pop('plant')-raw
        parts['physics']=raw
        timings.append(dict(parts,total_ms=sum(parts.values())))
    return dict(epochs=8,cells=len(cells),units='CUDA stream milliseconds, including host gaps',
                seed=seed,exclude_warmup_and_last=True,updates=timings,
                steady_mean={k:statistics.mean(r[k] for r in timings[1:7]) for k in timings[0]},
                checkpoint=row['checkpoint']['sha256'])

def on_policy(path,seed=8133):
    local()
    from p07 import gait
    from p08 import train
    from p02x.gpu import wp
    launch=wp.capture_launch
    taps=[]
    class Sample(gait.Trace):
        def capture_launch(self,graph):
            if self.i%40 or self.i<320 or self.i>=2240:
                return super().capture_launch(graph)
            def study(g):
                check(g is graph,'unrelated replay')
                row=kernels(self.sim,launch)
                d=self.sim.data
                nit=wp.to_torch(d.solver_niter)
                row.update(tick=self.i,mean_niter=nit.float().mean().item(),max_niter=nit.max().item(),
                           contacts=int(wp.to_torch(d.nacon)[0]),warnings=int(self.sim.warning.ne(0).sum()))
                taps.append(row)
            with patch.object(wp,'capture_launch',study):
                super().capture_launch(graph)
    path=Path(path);path.mkdir()
    with patch.object(gait,'Trace',Sample):
        row=train.train(path,'local-check-only','probe','coupled',seed)
    check(len(taps)==48 and row['optimizer_steps']==256,'profile clocks')
    return dict(taps=taps,seed=seed,n=512,scope='Every fourth policy decision during updates 2 to 7, first of ten cells. Exclude profiling run timings.')
