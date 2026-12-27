"""Panel-local deterministic forks for the frozen E12 evaluation. No policy or world merging."""
from __future__ import annotations

from dataclasses import dataclass

N, T = 384, 600
PANELS = ("now", "lag30", "straight")
GROUPS = ("turn", "stop_short", "stop_long", "load", "bias", "unseen_combo")
DURATIONS = (None, 20, 100, 50, 50, 100)
# Frozen command matrix (scripts/p03/cmd_eval.py). Reconstructed independently in audit().
WAITS = (187,192,178,189,196,167,210,177,205,187,208,200,198,211,170,213,
         206,213,213,189,207,174,177,185,171,179,166,200,207,165,189,195)
MODES = ("full", "head", "group")


def verify(ok, why):
    if not ok:
        raise ValueError(why)


def interval(world):
    verify(0 <= world < N, "E12 world")
    duration = DURATIONS[world//64]
    if duration is None:
        return None, T
    start = WAITS[world%32]
    return start, start+duration


def fork(world, mode):
    if mode == "full":
        return 0, 0
    if mode == "head":
        return (min(WAITS)+20,)*2
    verify(mode in ("group","exact"), "unknown scheme")
    duration = DURATIONS[world//64]
    if not duration:
        return T, T
    cut = min(WAITS)+duration if mode=="group" else interval(world)[1]
    return cut, cut+30


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    pick: tuple[int,...]
    expand: tuple[int,...]

    @property
    def work(self):
        return (self.end-self.start)*len(self.pick)


def plan(mode, policies=1):
    """Full rows are in panel, policy, original-world order. Fork at the input, before action t."""
    verify(isinstance(policies,int) and 1<=policies<=24, "policy count")
    width = policies*N
    limits = [fork(i, mode) for i in range(N)]
    times = sorted({0, T} | {t for pair in limits for t in pair})
    verify(times[0]==0 and times[-1]==T, "cut points")
    old = None
    windows = []
    for lo,hi in zip(times,times[1:]):
        index, pick, expand = {}, [], []
        for flat in range(width*3):
            label, row = divmod(flat,width)
            first, second = limits[row%N]
            owner = 0 if lo<first else min(label, 1 if lo<second else 2)
            identity = owner*width+row
            if identity not in index:
                index[identity] = len(pick)
                pick.append(identity)
            expand.append(index[identity])
        verify(len(set(pick))==len(pick) and all(pick[v]%width==i%width for i,v in enumerate(expand)),
               "cross-policy or cross-world ownership")
        if old is not None:
            parent = [old.expand[i] for i in pick]
            verify(all(parent[v]==old.expand[i] for i,v in enumerate(expand)), "descendants merged")
        old = Window(lo, hi, tuple(pick), tuple(expand))
        windows.append(old)
    return windows


def budget(mode, policies=24):
    """World-actions only, before launch, copy, split, learning or scoring overhead."""
    nominal = 3*N*T*policies
    windows = plan(mode)
    work = sum(x.work for x in windows)*policies
    return dict(nominal=nominal, work=work, microsteps=100*work, avoided_fraction=1-work/nominal,
                windows=[[x.start,x.end,len(x.pick)*policies] for x in windows])


def audit(matrix):
    """Validate every request prefix against the actual command matrices, including phases and loads."""
    import numpy as np
    rng = np.random.default_rng(873251)
    for lo,hi in ((0,2*np.pi),(.12,.25),(.16,.30)):
        rng.uniform(lo,hi,32)
    verify(tuple(rng.integers(165,216,32))==WAITS, "wait reconstruction")
    verify(tuple(matrix)==PANELS, "panel order")
    base = matrix["now"]
    verify([interval(w) for w in range(N)] ==
           [(int(a),int(b)) if a>=0 else (None,T) for a,b in zip(base["stop"],base["restart"])],
           "schedule")
    for z in matrix.values():
        verify(z.keys()==base.keys(), "command fields")
        for k in z.keys()-{"omega"}:
            verify(np.array_equal(z[k],base[k]),"panel input "+k)
    for i in range(N):
        for left,right,t in (("now","lag30",fork(i,"exact")[0]),
                             ("lag30","straight",fork(i,"exact")[1])):
            a,b = matrix[left]["omega"][:,i],matrix[right]["omega"][:,i]
            verify(len(a)==len(b)==T and np.array_equal(a[:t],b[:t]) and (t==T or a[t]!=b[t]),
                   "first differing command")
    return {name:budget(name) for name in (*MODES,"exact")}
