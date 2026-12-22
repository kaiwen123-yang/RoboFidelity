"""CPU checks for the V3 update receipts, storage ownership and packing indices."""
from collections import Counter
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_resident_pool as impl
from tools.rf_world_state import check,load,digest,save
from robofidelity import resident22,roster21
t=impl.t


def canonical(rows,correct=False):
    # Old records reference the final mutable totals object. Reconstruct every
    # historical row only if the original per-update state fingerprint agrees.
    changes=0
    for seed,group in rows.items():
        counter=Counter()
        for u,row in enumerate(group,1):
            check(row["update"]==u and row["seed"]==int(seed),"learner clock")
            counter.update(row["fields"]["counts"])
            total=dict(counter)
            check(impl.old.fingerprint(total)==row["state"]["totals"],"total hash "+seed+" "+str(u))
            if total!=row["fields"]["totals"]:
                check(correct and u<len(group) and row["fields"]["totals"]==group[-1]["fields"]["totals"],
                      "unexpected counter disagreement")
                changes+=1
                row["fields"]["totals"]=total
    return changes


def schedule(path):
    raw=load(path)
    pool=roster21.Pool(roster21.requests(raw["first"],raw["scale"],raw["policy"]!="fifo"),policy=raw["policy"])
    hist=raw["history"]
    pool.restore(hist)
    check(pool.complete() and {str(s):v for s,v in pool.done.items()}==raw["registered"],"clock")
    old=sum(s in x and x[i]!=s for x,y in zip(hist,hist[1:]) for i,s in enumerate(y))
    mapping=resident22.replay(hist)
    check(not mapping["moves"] and mapping["admissions"]==4,"slot retirement")
    work=[sum(pool.tasks[s].quota for s in row) for row in mapping["rows"]]
    check(work==[q["high"] for q in raw["timing"]],"unchanged private budgets")
    changes=canonical(raw["records"],True)
    summary=dict(source=digest(path),moves_before=old,moves_after=mapping["moves"],
                 retained=mapping["retentions"],admitted=mapping["admissions"],slot_map=mapping["rows"],
                 high=work,updates=sum(pool.done.values()),reconstructed=changes,elapsed_s=raw["elapsed_s"])
    return summary,raw["records"]


def addresses():
    rng=random.Random(104712)
    quotas=[[0]*8,[512]*8,[0,512,1,511,31,32,255,257],[511,0,512,256,32,31,0,512]]
    quotas.extend([[rng.randrange(513) for _ in range(8)] for _ in range(252)])
    for q in quotas:
        bits=[]
        for n in q:
            b=[True]*n+[False]*(512-n)
            rng.shuffle(b)
            bits.extend(b)
        ref=sorted(range(4096),key=lambda i:not bits[i])
        check(resident22.addresses(bits,q)==ref,"stable compaction")
        bits[0]=not bits[0]
        try:resident22.addresses(bits,q)
        except ValueError:pass
        else:raise ValueError("missing quota guard")
    return dict(matched=len(quotas),rejected=len(quotas),worlds=4096)


def frames():
    slab=impl.AuditSlab()
    clients=[SimpleNamespace(frames=[]) for _ in range(8)]
    expected=[[] for _ in range(8)]
    rng=t.Generator().manual_seed(191221)
    for j in range(32):
        xs=[t.rand(4096,generator=rng)>.75,t.randn(10,4096,4,generator=rng),
            t.randn(10,4096,2,generator=rng),*[t.randn(4096,n,generator=rng) for n in (19,18,12)],
            t.randint(3,(4096,),generator=rng,dtype=t.int32),t.rand(4096,generator=rng)>.99,
            t.rand(4096,generator=rng)>.99]
        slab.add(*xs)
        for i,values in enumerate(expected):
            sl=slice(i*512,i*512+512)
            values.append((xs[0][sl].clone(),xs[1][:,sl].clone(),xs[2][:,sl].clone(),
                           *(x[sl].clone() for x in xs[3:])))
        for x in xs:x.zero_()
    slab.flush(clients)
    sums=[impl.old.fingerprint(x) for x in expected]
    check(sums==[impl.old.fingerprint(c.frames) for c in clients],"frame hash")
    check(not slab.calls and slab.transfers==9,"batch")
    # Do not retain the other seven clients through a view in a suspended state.
    sample={k:v[512:1024] for k,v in zip(("q","v","u"),xs[3:6],strict=True)}
    copied=impl.compact(sample)
    check(impl.old.fingerprint(copied)==impl.old.fingerprint(sample),"carry")
    for k,v in copied.items():
        check(v.data_ptr()!=sample[k].data_ptr() and v.untyped_storage().nbytes()==v.nbytes,"private storage")
    return dict(digests=sums,per_update_frame_reads_before=32*8*9,per_update_frame_reads_after=slab.transfers,
                payload_bytes=sum(x.nbytes for x in slab.storage))


def run(base,out):
    data={}
    for test in ("pool","sustained"):
        group={}
        for variant in ("ref","flow","resume"):
            case=test+"-"+variant
            data[case],group[variant]=schedule(base/(case+".json"))
        check(group["ref"]==group["flow"]==group["resume"],"identity across schedules")
    save(out,dict(schedules=data,addresses=addresses(),frames=frames(),source=digest(__file__),
                  scope="Prior V3 receipts, CPU index oracle and synthetic frame equivalence. No GPU timing."))


if __name__=="__main__":
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    t.set_num_threads(1)
    run(Path(sys.argv[1]),Path(sys.argv[2]))
