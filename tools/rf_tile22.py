"""Keep a single 8192-world plant, with two immutable eight-policy arithmetic tiles."""
from types import SimpleNamespace
from pathlib import Path
import hashlib
import torch as t
from tools import rf_wide as wide
from tools.rf_pool import check, sha, read
from tools.rf_width22 import pool, TRACK, W, stamp


def views(bank):
    # Parameters, moments and steps stay in the original 16-policy storage.
    tiles = []
    for start in (0, TRACK):
        b = object.__new__(wide.Bank)
        b.__dict__.update(vars(bank))
        sl = slice(start,start+TRACK)
        b.s = TRACK
        b.p = [x[sl].detach().requires_grad_() for x in bank.p]
        b.m, b.v = ([z[sl] for z in seq] for seq in (bank.m,bank.v))
        b.step = bank.step[sl]
        tiles.append(b)
    return tiles


def install(p):
    check(p.s==16, "expected sixteen policies")
    tiles = views(p.bank)

    def forward(name,x,depth=None):
        return t.cat([b.run(name,z,depth) for b,z in zip(tiles,x.split(TRACK),strict=True)])
    p.bank.run = forward

    def learn(batch):
        out = []
        for i,b in enumerate(tiles):
            sl = slice(TRACK*i,TRACK*(i+1))
            unit = SimpleNamespace(s=TRACK,w=p.w,bank=b,gen=p.gen[sl],sim=p.sim,device=p.device,a=p.a)
            out.append(wide.Pool.learn(unit,[x[sl] for x in batch]))
        return tuple(t.cat(z) for z in zip(*out,strict=True))
    return learn


def fingerprint(p, i, batch):
    sl = slice(i*W,(i+1)*W)
    def digest(values):
        h=hashlib.sha256()
        for x in values:
            h.update(stamp(x).encode())
        return h.hexdigest()
    return dict(rollout=digest([x[i] for x in batch]),physics=digest([x[sl] for x in p.sim.carry().values()]),
                feedback=digest([x[:,sl] for x in (p.sim.trace,p.sim.xy,p.sim.pos)]),
                task=digest([getattr(p,key)[sl] for key in p.STATE]),
                history=digest([p.hist.hist[:,sl],p.hist.last[sl],p.shape.held[sl],p.boot_obs[sl],p.prior[sl]]),
                net=digest([x[i] for x in p.bank.p]),adam=digest([p.bank.step[i]]+[x[i] for x in p.bank.m+p.bank.v]),
                rng=stamp(p.gen[i].get_state()))


def actor(p,i):
    h=hashlib.sha256()
    for name,x in sorted(p.bank.export(i)["actor"].items()):
        h.update(name.encode())
        h.update(x.contiguous().numpy().tobytes())
    return h.hexdigest()


def joined(job, dest, base):
    """Extra check inside each learn/tile job. Compare both tiles through 12 actual updates."""
    dt=job["dt"]
    refs=[pool(8,dt,dest/f"ref{i}",i*8) for i in range(2)]
    candidate=pool(16,dt,dest/"joint")
    update=install(candidate)
    first=None
    rows=[]
    warnings=0
    for step in range(1,13):
        digests=[]
        for p in [*refs,candidate]:
            batch=p.rollout()
            if p is candidate:
                warnings+=int(batch[14].sum().item())
                update(batch)
            else:
                p.learn(batch)
            check(bool((p.bank.step==32*step).all()),"Adam work")
            digests.extend(fingerprint(p,i,batch) for i in range(p.s))
        different=[]
        for i in range(16):
            for k,a in digests[i].items():
                b=digests[16+i][k]
                if a!=b:
                    if first is None:
                        first=dict(update=step,seed=978001+i,field=k,reference=a,actual=b)
                    different.append([i,k])
        rows.append(dict(update=step,different=different,common=sum(digests[i]==digests[16+i] for i in range(8)),
                         matched=sum(digests[i]==digests[16+i] for i in range(16)),
                         hashes=digests if step in (1,4,12) or (first and first["update"]==step) else None))
    # Anchor the first eight against the actual old fixed-width runs, not just a paired rerun.
    key="bench1-"+("e02" if dt==.2 else "e10")+"-8-420"
    q=Path(base)/"next22/device"
    path=q/"r0"/key/"complete.json"
    check(sha(path)==read(q/"receipts"/(key+".json"))["evidence"],"anchor drift")
    saved=read(path)["learners"]
    anchors=[saved[str(978001+i)]["checkpoint"]["actor"] for i in range(8)]
    counts=[sum(actor(p,i)==a for i,a in enumerate(anchors)) for p in (refs[0],candidate)]
    return dict(first=first,trace=rows,warning_flags=warnings,anchor=key,anchor_sha=sha(path),
                ref_matches=counts[0],candidate_matches=counts[1],
                exact=first is None and counts==[8,8] and warnings==0,
                scope="Closed loop, one 16-policy plant, learner tiles of eight. No timing credit.")
