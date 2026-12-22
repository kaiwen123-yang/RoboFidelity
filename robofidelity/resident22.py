"""Keep the slot binding stable across admission barriers. No policy choice changes."""
from itertools import accumulate


def place(previous,ready,capacity=8):
    """Map this barrier's authorized cohort into resident storage.
    Caller owns saving a suspended client before its slot is reused.
    """
    if len(ready)!=capacity or len(set(ready))!=capacity:
        raise ValueError("complete distinct physical cohort required")
    if previous and (len(previous)!=capacity or len(set(previous))!=capacity):
        raise ValueError("invalid occupancy")
    if not previous:return list(ready)
    keep=set(previous)&set(ready)
    free=iter(s for s in ready if s not in keep)
    return [s if s in keep else next(free) for s in previous]


def prefix(quotas):
    if len(quotas)!=8 or any(type(q) is not int or not 0<=q<=512 for q in quotas):
        raise ValueError("private count")
    return tuple(accumulate(quotas,initial=0))


def addresses(bits,quotas):
    """CPU oracle for the two concurrent class-specific index tables."""
    bounds=prefix(quotas)
    if len(bits)!=4096:raise ValueError("length")
    ids=[None]*4096
    for i in range(8):
        seen=0
        for j in range(512):
            src=i*512+j
            if bits[src]:
                dst=bounds[i]+seen
                seen+=1
            else:
                dst=bounds[-1]+i*512-bounds[i]+j-seen
            if not 0<=dst<4096 or ids[dst] is not None:raise ValueError("scatter collision")
            ids[dst]=src
        if seen!=quotas[i]:raise ValueError("quota mismatch")
    return ids


def replay(seq):
    previous=[]
    stable=[]
    moves=kept=joins=0
    for row in seq:
        ordered=place(previous,row)
        if previous:
            kept+=len(set(ordered)&set(previous))
            joins+=len(set(ordered)-set(previous))
            moves+=sum(k in previous and previous.index(k)!=i for i,k in enumerate(ordered))
        stable.append(ordered)
        previous=ordered
    return dict(rows=stable,moves=moves,retentions=kept,admissions=joins)
