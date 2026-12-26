"""Fixed-shape GPU learning, adjoint diagnostics and live-state migration."""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace
from unittest.mock import patch

from tools.rf_pool import check,sha,read
from robofidelity import graph26


def make(dest,seeds,dt,mode):
    from tools import rf_wide as wide, rf_worker23 as old
    args=SimpleNamespace(device="cuda",seeds=list(seeds),slots=len(seeds),worlds=512,dt=dt,arm="tile",
                         tolerance=1e-8,integrator="euler",determinism="constraint",iterations=0,soft_ms=0.,
                         stack="4.2.0",allow_slow=False,nconmax=32,reverse_order=False)
    dest.mkdir()
    p=wide.Pool(args,dest)
    if mode=="eager" and p.s==16:
        from tools.rf_tile22 import install as two_tiles
        p.learn=two_tiles(p)
    elif mode=="eager":
        old.install(p)
    elif mode=="graph":
        graph26.install(p)
    else:
        check(mode=="native","mode")
    for i in range(len(seeds)):
        p.fill(i)
    return p


def update(pool,track):
    import torch as t
    from tools.rf_tile22 import fingerprint
    begin=pool.sync()
    batch=pool.rollout()
    t1=pool.sync()
    result=pool.learn(batch)
    t2=pool.sync()
    for i in range(pool.s):
        pool.slot[i]["update"]+=1
    check(all(pool.slot[i]["update"]*32==int(x) for i,x in enumerate(pool.bank.step.tolist())),"private Adam")
    check(all(bool(t.isfinite(x).all()) for x in result),"learning finite")
    rows=pool.log(batch,result)
    stamps={}
    for i in track:
        seed=str(pool.slot[i]["seed"])
        stamps[seed]=dict(**fingerprint(pool,i,batch),metrics=hashlib.sha256(
            json.dumps(rows[i],sort_keys=True,allow_nan=False).encode()).hexdigest())
    return dict(identities=stamps,rollout_s=t1-begin,learn_s=t2-t1,
                audit_s=pool.sync()-t2,flags=int(batch[14].sum().item()))


def mismatch(ref,test):
    check(len(ref)==len(test) and len(ref)>0,"updates")
    bad=[]
    for u,(r,y) in enumerate(zip(ref,test,strict=True),1):
        a,b=r["identities"],y["identities"]
        check(a.keys()==b.keys(),"private identities")
        for seed,d in a.items():
            check(d.keys()==b[seed].keys(),"signature fields")
            for k,h in d.items():
                if b[seed][k]!=h:
                    bad.append([u,int(seed),k,h,b[seed][k]])
    return dict(first=bad[0] if bad else None,unequal=len(bad),
                changed_fields=dict(collections.Counter(z[2] for z in bad)))


def training(folder,job):
    import torch as t
    t.set_num_threads(1)
    start=time.perf_counter()
    p=make(folder/"go2",job["seeds"],job["dt"],job["method"])
    init=p.sync()-start
    rows=[]
    for step in range(job["updates"]):
        rows.append(update(p,range(p.s)))
        print(job["method"],step+1,rows[-1]["rollout_s"],rows[-1]["learn_s"],flush=True)
    elapsed=p.sync()-start
    if job["method"]=="graph":
        check(all(r.graph is not None and r.calls==job["updates"]*32 for r in p.replays),"graph not replayed")
    return dict(eligible=True,trace=rows,init_s=init,inside_s=elapsed,
                steady_medians={k:statistics.median(r[k] for r in rows[2:]) for k in ("rollout_s","learn_s")},
                warning_actions=sum(r["flags"] for r in rows),peak_torch=t.cuda.max_memory_allocated(),
                work=p.n*32*job["updates"],scope="Timed 12-update development loop including audit. Compare only paired trajectories.")


def migration(folder,job):
    """8 → 24 with new partners, two peer replacements, then 24 → 8 in reversed order."""
    import torch as t
    t.set_num_threads(1)
    targets=job["seeds"][:8]
    peers=job["seeds"][8:]
    check(len(set(job["seeds"]))==26,"capacity")
    dt=job["dt"]
    ref=make(folder/"ref",targets,dt,"eager")
    def save(pool,order,tag):
        tic=pool.sync()
        bank={pool.slot[i]["seed"]:graph26.take(pool,i) for i in order}
        path=folder/(tag+".pt")
        t.save(bank,path)
        return dict(name=tag,bytes=path.stat().st_size,sha=sha(path),save_s=pool.sync()-tic)
    def load(pool,order,stamp):
        tic=pool.sync()
        path=folder/(stamp["name"]+".pt")
        check(sha(path)==stamp["sha"],"resume file")
        bank=t.load(path,map_location="cpu",weights_only=True)
        check(set(bank)==set(targets),"private bank")
        for pos in order:
            graph26.restore(pool,pos,bank[pool.slot[pos]["seed"]])
        stamp["read_s"]=pool.sync()-tic
    reference=[]
    for step in range(8):
        reference.append(update(ref,range(8)))
        if step==1:
            snap=save(ref,range(8),"eight")
    joined=[v for i,x in enumerate(reversed(targets)) for v in (peers[i],x,peers[i+8])]
    positions=list(range(1,24,3))
    p=make(folder/"joined",joined,dt,job["method"])
    load(p,positions,snap)
    trace=[]
    for step in range(4):
        trace.append(update(p,positions))
        if step==1:
            p.line=peers[16:]
            for i in (0,23):
                p.fill(i)
                p.prior[i*p.w:(i+1)*p.w]=True
    last=save(p,positions,"wide")
    tail=make(folder/"tail",targets[3:]+targets[:3],dt,job["method"])
    load(tail,range(8),last)
    trace.extend(update(tail,range(8)) for _ in range(2))
    cmp=mismatch(reference[2:],trace)
    if cmp["first"]:
        cmp["first"][0]+=2
    return dict(eligible=not cmp["first"],comparison=cmp,reference=reference,moved=trace,
                transfers=[snap,last],scope="Eight targets, six subsequent updates. Save/load includes private states and last feedback, two peers replaced. Target identity only.")


def adjoint(folder,job):
    """Look inside the first minibatch, hold forward baddbmm and change only bias reduction."""
    import torch as t
    from tools import rf_wide as wide
    from tools.rf_width22 import stamp
    t.set_num_threads(1)
    k=len(job["seeds"])
    src=make(folder/"src",job["seeds"],job["dt"],"eager")
    batch=src.rollout()
    generator=[g.get_state() for g in src.gen]
    original=t.baddbmm
    class StopProbe(Exception):
        pass

    class TileBias(t.autograd.Function):
        @staticmethod
        def forward(ctx,out,bias):
            return out
        @staticmethod
        def backward(ctx,grad):
            return grad,t.cat([piece.sum(1,keepdim=True) for piece in grad.split(8)])

    def probe(n,split):
        book=wide.Bank(n,src.device)
        g=[]
        for i in range(n):
            gen,_=book.assign(i,job["seeds"][i])
            gen.set_state(generator[i])
            g.append(gen)
        p=SimpleNamespace(bank=book,s=n,w=512,gen=g,sim=src.sim,device=src.device,a=src.a)
        mat=[]
        changes={}
        def record(key,x):
            changes[key]=x.detach()[:8].contiguous().clone()
        def affine(bias,x,weight):
            j=len(mat)
            y=(TileBias.apply(original(bias.detach(),x,weight),bias) if split else original(bias,x,weight))
            record(f"forward{j}",y)
            def observe(grad):
                record(f"adjoint{j}",grad)
                record(f"bias_full{j}",grad.sum(1))
                record(f"bias_local{j}",grad[:8].sum(1))
            y.register_hook(observe)
            mat.append(y.shape[1:])
            return y
        def stop(grads):
            import sys
            scope=sys._getframe(1).f_locals
            for key in ("adv","value","mu","ratio","policy","critic","predict","bend"):
                record(key,scope[key])
            for j,x in enumerate(grads):
                record(f"gradient{j}",x)
            norm=wide.Bank.adam(book,grads)
            record("norm",norm)
            for j,x in enumerate(book.p):
                record(f"parameter{j}",x)
            raise StopProbe
        book.adam=stop
        with patch.object(t,"baddbmm",affine):
            try:
                wide.Pool.learn(p,[x[:n] for x in batch])
            except StopProbe:
                pass
        check("norm" in changes and len(mat)==11,"probe coverage")
        return changes,mat
    ref,dims=probe(8,False)
    rows={}
    for method,n,split in (("repeat",8,False),("native",k,False),("bias8",k,True)):
        got,sizes=probe(n,split)
        check(dims==sizes and ref.keys()==got.keys(),"adjoint fields")
        differences={}
        for key,x in ref.items():
            y=got[key]
            if not t.equal(x.view(t.uint8),y.view(t.uint8)):
                differences[key]=dict(unequal=int((x!=y).sum()),max_abs=float((x-y).abs().max()),
                                       expected=stamp(x),actual=stamp(y))
        rows[method]=differences
        del got
    check(not rows["repeat"],"unstable reference")
    return dict(eligible=True,rows=rows,dimensions=dims,parameters=src.bank.kind,
                fields=len(ref),scanned=8,input_hash=[stamp(x) for x in batch],
                scope="First shuffled minibatch, native adjoints vs changing bias derivative only. No production speed claim.")
