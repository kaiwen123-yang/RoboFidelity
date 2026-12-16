"""Independent inclusive solver clock for the 10-step MJWarp conditional graph.
CUPTI traces can report one solve-body event per substep irrespective of niter.
Use external events around solve and the complete step, on a separate rollout.
"""
from pathlib import Path
import statistics as st,os
from unittest.mock import patch
import torch
from p07.common import check
from p08.v3_profile import local

def run(path,seed=8133):
    local()
    from p02x.gpu import wp,mw
    from mujoco_warp._src import solver
    from p07 import gait
    from p08 import train
    wp.init();wp.set_device('cuda:0')
    stream=wp.get_stream()
    original=solver.solve
    step=mw.step
    edges=[[wp.Event(device='cuda:0',enable_timing=True) for _ in range(4)] for _ in range(10)]
    iterations=[wp.empty(512,dtype=int,device='cuda:0') for _ in range(10)]
    keep=[]
    taps=[]
    current=None
    def record(col):
        stream.record_event(edges[current][col],external=True)
    def solve(m,d):
        if current is None:return original(m,d)
        record(1)
        original(m,d)
        record(2)
    def dispatch(m,d):
        nonlocal current
        if not stream.is_capturing:return step(m,d)
        current=len(keep)
        check(current<10 and d.nworld==512,'one Plant only')
        record(0)
        step(m,d)
        record(3)
        wp.copy(iterations[current],d.solver_niter)
        keep.append(current)
        current=None
    class Sample(gait.Trace):
        def capture_launch(self,graph):
            sampled=(self.i%40==0 and 320<=self.i<2240)
            super().capture_launch(graph)
            if sampled:
                wp.synchronize_stream(stream)
                arr=torch.stack([wp.to_torch(x)for x in iterations]).cpu().numpy()
                for index,e in enumerate(edges):
                    t=[float(wp.get_event_elapsed_time(u,v,False)) for u,v in zip(e,e[1:])]
                    check(min(t)>=0 and sum(t)>0,'invalid graph timestamps')
                    it=arr[index]
                    taps.append(dict(cell=self.i-1,step=index,ms=t,mean_iter=float(it.mean()),
                                     maximum=int(it.max()),fraction_gt_5=float((it>5).mean())))
    path=Path(path);path.mkdir()
    with patch.object(gait,'Trace',Sample),patch.object(solver,'solve',solve),patch.object(mw,'step',dispatch):
        row=train.train(path,'local-check-only','probe','coupled',seed)
    check(len(keep)==10 and len(taps)==480 and row['optimizer_steps']==256,'timed events')
    return summary(taps,seed)

def summary(taps,seed):
    import numpy as np
    arr=np.array([r['ms']for r in taps])
    maximum=np.array([r['maximum'] for r in taps])
    mean=np.array([r['mean_iter']for r in taps])
    by={}
    for n in sorted(set(maximum.tolist())):
        mask=maximum==n
        by[str(n)]=dict(count=int(mask.sum()),median_solve_us=1000.*float(np.median(arr[mask,1])))
    return dict(seed=seed,steps=len(taps),units=['before_solve_ms','solve_ms','after_solve_ms'],
        mean_ms=arr.mean(0).tolist(),solver_fraction=float(arr[:,1].sum()/arr.sum()),
        iterations_mean=float(mean.mean()),iterations_max_mean=float(maximum.mean()),
        corr_max_solver=float(np.corrcoef(maximum,arr[:,1])[0,1]),
        corr_mean_solver=float(np.corrcoef(mean,arr[:,1])[0,1]),
        mean_active_fraction=float(mean.sum()/maximum.sum()),by_max_it=by,taps=taps,
        scope='Instrumented physics graph including the full Newton loop. 48 training feedback cells, 10 consecutive substeps per cell. CUDA event overhead included. Separate run for end-to-end rates.')
