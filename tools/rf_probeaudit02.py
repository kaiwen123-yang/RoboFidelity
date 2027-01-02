"""Finite population error at alternative paired sample counts, using actual full-population observations."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_review27 as stats,rf_cross02 as cross
from tools.rf_pool import check,read


def scale(k):
    check(type(k) is int and 2<=k<=8,"must be inside the randomized two fine and six coarse units")
    return (1./k-1./16)/(1./2-1./16)


def fraction(k):
    """Two extra coarse actions, then k-2 extra fine actions, on each of the four boundaries."""
    scale(k)
    return 4*(2*10+(k-2)*20)/6400.


def tally(groups):
    check(len(groups) in (1,2) and all(len(g)==12 for g in groups),"training blocks")
    def gather(key):
        return [[math.fsum(v[key] for v in measurements) for measurements in group] for group in groups]
    paired,split,target=[gather(k) for k in ("paired","independent","target_energy")]
    check(all(v>0 for g in target for v in g) and all(v>0 for g in split for v in g),"nonzero reference")
    ratio=stats.summary(target,paired,"ratio")
    events=[v for g in groups for measurements in g for v in measurements]
    options={}
    for k in range(2,9):
        options[str(k)]=dict(error_to_energy=scale(k)*ratio["estimate"],
            interval95=[v*scale(k) for v in ratio["interval95"]],extra_fraction=fraction(k),
            below_energy=sum(v["paired"]*scale(k)<v["target_energy"] for v in events))
    def first(which):
        for k,v in options.items():
            if (v["interval95"][1] if which else v["error_to_energy"])<=1:
                return int(k)
        return None
    return dict(paired_to_split=stats.summary(split,paired,"ratio"),paired_to_energy=ratio,
                segments=len(events),lower_than_split=sum(v["paired"]<v["independent"] for v in events),
                k_scenarios=options,first_k_point=first(False),first_k_upper_component=first(True))


def summarize(sets):
    out={}
    for robot in cross.ROBOTS:
        groups=[]
        for i,table in enumerate(sets):
            q=table[robot]["proxy"]
            ids=cross.SEEDS[i*12:i*12+12]
            check(q["robot"]==robot and q["arm"]=="neutral" and q["block"]==i and
                q["fit"]==sets[0][robot]["proxy"]["fit"] and
                q["source_plan"]==sets[0][robot]["proxy"]["source_plan"] and
                sorted(map(int,q["census"]))==list(ids),"block and frozen model")
            group=[]
            for s in ids:
                rows=q["census"][str(s)]
                check([(x["update"],x["tick"]) for x in rows]==[(u,t) for u in cross.POINTS
                      for t in (0,8,16,24)],"complete paired population")
                check(all(min(v["paired"],v["independent"],v["target_energy"])>=0
                          and math.isfinite(v["target_energy"]+v["paired"]+v["independent"]) for v in rows),
                          "finite energies")
                group.append(rows)
            groups.append(group)
        reporting={"all":tally(groups)}
        for u in cross.POINTS:
            strata=[[[v for v in row if v["update"]==u] for row in g] for g in groups]
            reporting[str(u)]=tally(strata)
        out[robot]=reporting
    return dict(results=out,identities_per_robot=len(sets)*12,formal_speedup=None,
        scope="Conditional on measured states. Only k=2 ran during training. No claim about an improved policy.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    args=p.parse_args()
    z=summarize([read(args.path/f"paired-signal-{i}.json") for i in (0,1)])
    print(json.dumps(z,indent=2,sort_keys=True,allow_nan=False))
