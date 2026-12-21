"""Sealed calibration and held-out evaluation. Times are per full Go2 action."""
from statistics import median
from math import isfinite

N=4096
WIDTHS=(*range(0,2049,128),2560,3072,3584,3968,4096)
CANDIDATES=("two","dual","pack")
QUOTAS=(0,128,256)


def methods(k):
    return ("direct",) if k in (0,N) else CANDIDATES


def freeze(rows):
    assert rows and all(x["part"]=="fit" for x in rows)
    k=rows[0]["k"]
    names=methods(k)
    assert len(rows)>=4 and all(x["k"]==k and set(x["ms"])==set(names) for x in rows)
    costs={m:median(x["ms"][m] for x in rows) for m in names}
    assert all(v>0 and isfinite(v) for v in costs.values())
    winner=min(names,key=costs.get)
    # Require repeated paired gains over the no-switch two-stream baseline.
    if len(names)>1 and winner!="dual":
        ratios=[x["ms"][winner]/x["ms"]["dual"] for x in rows]
        if median(ratios)>.98 or 3*sum(r<1 for r in ratios)<2*len(rows):winner="dual"
    return dict(route=winner,ms=costs[winner],by_route=costs)


def heldout(table,rows):
    assert all(x["part"]=="test" and x["k"] not in (0,N) for x in rows)
    auto=sum(x["ms"][table[str(x["k"])]["route"]] for x in rows)
    fixed={m:sum(x["ms"][m] for x in rows) for m in CANDIDATES}
    best=min(fixed,key=fixed.get)
    return dict(ms=auto,fixed_ms=fixed,strongest=best,saving_pct=100*(1-auto/fixed[best]),
                pairs=len(rows),vs_dual_pct=100*(1-auto/fixed["dual"]))
