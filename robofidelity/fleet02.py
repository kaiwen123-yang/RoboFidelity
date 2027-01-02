"""Run six distinct allocation jobs on the same 24 seeds. A job id never enters sampling or learning."""
from __future__ import annotations

from collections import Counter,defaultdict
from contextlib import contextmanager
from unittest.mock import patch

from robofidelity import roll02,graph26
from tools import rf_budget27 as base,rf_anchor02 as cohort
from tools.rf_pool import check,sha

RULES=("random","signed","physical","mixed","stable","reverse")
SEEDS=cohort.NEW[1]
SIZES={"serial":24,"two":48,"three":72,"waves":96,"refill":96,"six":144}
SPACE=10_000_000
FILL=base.new_seed


def token(arm,seed):
    check(arm in RULES and seed in SEEDS,"registered task and private seed")
    return (RULES.index(arm)+1)*SPACE+seed


def identity(label):
    rank,s=divmod(label,SPACE)
    check(1<=rank<=len(RULES) and s in SEEDS,"foreign task id")
    return RULES[rank-1],s


def schedule(mode,turn,updates):
    """Change partners and slots in turn two. Each seed is trained under every rule."""
    check(mode in SIZES and turn in (1,2) and updates in (12,64,512),"workload")
    width=SIZES[mode]
    arms=RULES if turn==1 else (RULES[3],RULES[5],RULES[1],RULES[4],RULES[0],RULES[2])
    packs=[[token(arm,s) for s in (SEEDS if turn==1 else SEEDS[::-1])] for arm in arms]
    def weave(groups):
        if turn==1:
            return [x for block in groups for x in block]
        return [x for col in zip(*groups,strict=True) for x in col]
    if mode=="refill":
        a,b,c=[weave(packs[i:i+2]) for i in (0,2,4)]
        blocks=[(a+b,updates//2),(c+b,updates//2),(c+a,updates//2)]
    else:
        count=width//24
        blocks=[(weave(packs[i:i+count]),updates) for i in range(0,6,count)]
    clock=Counter()
    for labels,n in blocks:
        check(len(labels)==len(set(labels)) and len(labels)<=width and len(labels)%8==0,"tile capacity")
        for x in labels:
            clock[x]+=n
    check(set(clock)=={token(a,s) for s in SEEDS for a in RULES}
          and set(clock.values())=={updates},"same workload")
    return blocks


class Owners:
    """The original controller state, draw and signals are private to (method, seed)."""
    interval=32

    def __init__(self):
        self.books={a:roll02.Book(SEEDS,a,self.interval) for a in RULES}

    def action(self,label,u,j,signal):
        arm,seed=identity(label)
        return self.books[arm].action(seed,u,j,signal)

    def state_for(self,label):
        arm,seed=identity(label)
        return self.books[arm].state[seed]

    def update(self,ids,signals,decisions,values):
        check(len(ids)==len({k for k,_ in ids}) and len(values)==len(ids),"one update per owner")
        groups=defaultdict(list)
        for pos,(label,_) in enumerate(ids):
            groups[identity(label)[0]].append(pos)
        for arm,indices in groups.items():
            own=[(identity(ids[i][0])[1],ids[i][1]) for i in indices]
            self.books[arm].update(own,[s[indices] for s in signals],
                                   [[z[i] for i in indices] for z in decisions],values[indices])

    def suspend(self,label):
        arm,seed=identity(label)
        return dict(label=label,private=self.books[arm].remove(seed))

    def resume(self,label,memory,u):
        arm,seed=identity(label)
        check(memory["label"]==label,"wrong allocation owner")
        self.books[arm].restore(seed,memory["private"],u)

    def export(self,root,trace):
        return {a:book.export(root/(a+"-allocation.npz"),trace[a]) for a,book in self.books.items()}


@contextmanager
def private(pool,i):
    """Expose the physical seed to existing migration/checkpoint functions, never a scheduler id."""
    slot=pool.slot[i]
    label=slot["seed"]
    a,s=identity(label)
    check(slot["folder"].name==str(s) and slot["folder"].parent.name==a,"worker binding")
    slot["seed"]=s
    try:
        yield s
    finally:
        slot["seed"]=label


def fill(root,pool,i,record):
    """The original fill always sees the real seed, including model initialization and task schedule."""
    path=pool.out
    label=pool.line[0]
    arm,s=identity(label)
    pool.out=path/arm
    pool.line[0]=s
    try:
        FILL(root,pool,i,record)
        slot=pool.slot[i]
        check(slot["seed"]==s and slot["folder"]==path/arm/str(s),"private work directory")
        slot["seed"]=label
    finally:
        pool.out=path


def create(root,folder,job,order,owners):
    factory=roll02.controller(owners)
    check(not (folder/"workers").is_file(),"worker root")
    with patch.object(base.budget,"Demand",factory),patch.object(base,"new_seed",fill):
        pool=base.make(root,folder/"workers",job,order,route=job["route"],table=None)
    check(pool.s==len(order) and pool.w==512 and not pool.line,"complete worker bank")
    return pool


class Migration:
    """One mid-job save of 48 sets of physics, learner and allocator state on a 96-slot GPU."""
    def __init__(self,path):
        self.path=path
        self.slots={}
        self.times={}

    def move(self,pool,owners,root,job,order,k):
        import torch as t
        check(pool.s==96 and len(order)==96 and k in (1,2),"migration point")
        tic=pool.sync()
        if k==1:
            check(not self.path.exists() and not self.slots and not pool.line,"fresh suspension")
            stored={}
            for i in range(48):
                label=pool.slot[i]["seed"]
                self.slots[label]=dict(pool.slot[i])
                with private(pool,i):
                    state=graph26.take(pool,i)
                stored[label]=dict(state=state,allocator=owners.suspend(label))
            t.save(stored,self.path)
            self.times.update(bytes=self.path.stat().st_size,sha256=sha(self.path),write_s=pool.sync()-tic)
            del stored
            tic=pool.sync()
            pool.line=list(order[:48])
            for i in range(48):
                fill(root,pool,i,job)
            self.times["fill_s"]=pool.sync()-tic
        else:
            check(sha(self.path)==self.times["sha256"],"suspended bytes changed")
            stored=t.load(self.path,map_location="cpu",weights_only=True)
            check(set(stored)==set(self.slots)==set(order[48:]),"wrong owners to restore")
            for i,label in enumerate(order[48:],48):
                check(pool.slot[i]["update"]==job["updates"],"replacing an unfinished learner")
                pool.slot[i]=self.slots[label]
                with private(pool,i):
                    graph26.restore(pool,i,stored[label]["state"])
                owners.resume(label,stored[label]["allocator"],pool.slot[i]["update"])
            self.times["restore_s"]=pool.sync()-tic
        check([s["seed"] for s in pool.slot]==order and not pool.line,"changed slot order")


def snapshot(pool,i,durable):
    """Short screens use the same exported weights, state fingerprints and no redundant checkpoint."""
    import torch as t
    from tools.rf_tile22 import actor
    with private(pool,i):
        if durable:
            result=pool.checkpoint(i)
            path=pool.slot[i]["folder"]/result["name"]
            check(len(result["identity"])==7 and result["sha256"]==sha(path),"saved checkpoint")
            return result
        check(all(bool(t.isfinite(v[i]).all()) for v in pool.bank.p),"nonfinite weights")
        return dict(actor=actor(pool,i))
