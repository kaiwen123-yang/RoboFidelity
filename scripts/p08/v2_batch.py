"""Two independent learners. Fuse status transfers and reuse the action inputs."""
from contextlib import contextmanager
import time
from p08 import fast_vector as v
from p07.common import check

def run(sim,lanes,updates,rollout):
    import torch
    offsets=[slice(i*v.N,(i+1)*v.N) for i in range(len(lanes))]
    check(sim.n==v.N*len(lanes),'batch size')
    t0=time.perf_counter()
    buffers=None
    for iteration in range(updates):
        proposals=[next(lane) for lane in lanes]
        for j in range(rollout):
            with torch.no_grad():
                if buffers is None:
                    buffers=tuple(x.new_empty((sim.n,*x.shape[1:])) for x in proposals[0])
                for group,dst in zip(zip(*proposals),buffers):
                    torch.cat(group,dim=0,out=dst)
                actions,bias,down=buffers
                check(actions.shape==(sim.n,12) and bias.shape==down.shape==(sim.n,),'input shape')
                up,fall,bad,invalid,warn=sim.step(actions,bias,down)
                # One device-to-host transfer instead of separate finite and
                # per-lane reset barriers. No mask, reset or RNG is shared.
                invalid_flag=invalid.any()
                if len(lanes)>1:
                    for z,sl in zip(sim.vector_traces,offsets):
                        z.tr.copy_(sim.wp.tr[:,sl])
                        z.xy.copy_(sim.wp.xy[:,sl])
            masks=[lane.send((up[sl],fall[sl],bad[sl],warn[sl],sim.wp.i))
                   for lane,sl in zip(lanes,offsets)]
            with torch.no_grad():
                failed,*active=torch.stack([invalid_flag,*[m.any() for m in masks]]).tolist()
                if failed:
                    world=int(invalid.nonzero()[0,0])
                    raise ValueError(f'invalid plant {iteration+1}/{j} lane {world//v.N} world {world%v.N}')
                if any(active):
                    mask=torch.cat(masks)
                    q=sim.q[~mask].clone();vel=sim.v[~mask].clone()
                    sim.reset(mask)
                    check(torch.equal(sim.q[~mask],q)and torch.equal(sim.v[~mask],vel),'neighbor reset')
            proposals=[lane.send(flag) for lane,flag in zip(lanes,active)]
        check(all(y is None for y in proposals),'update barrier')
    sim.wp.synchronize()
    elapsed=time.perf_counter()-t0
    records=[]
    for lane in lanes:
        try:next(lane)
        except StopIteration as done:records.append(done.value)
        else:raise RuntimeError('missing lane receipt')
    return records,elapsed

@contextmanager
def enabled():
    old=v._run
    try:
        v._run=run
        yield
    finally:v._run=old
