"""Exact finite-list sensitivity of the number of confirmations. No claims about retraining or time."""
from __future__ import annotations

from collections import Counter
from math import comb
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.rf_pool import check,read,sha
from tools.rf_review27 import summary

NAMES=("v3","fine","coarse")


def block(vectors,take,k):
    check(vectors and 0<take<=len(vectors) and k>0 and len(vectors[0])>=1,"finite list")
    dimension=len(vectors[0])
    states=Counter({(0,)+(0,)*dimension:1})
    for i,x in enumerate(vectors):
        check(len(x)==dimension and all(v in (0,1) for v in x),"binary status")
        new=Counter()
        for state,count in states.items():
            if state[0]+len(vectors)-i-1>=take:
                new[state]+=count
            if state[0]<take:
                nxt=tuple(min(k,z+v) for z,v in zip(state[1:],x,strict=True))
                new[(state[0]+1,*nxt)]+=count
        states=new
    check(sum(states.values())==comb(len(vectors),take) and all(z[0]==take for z in states),"subsets")
    return Counter({z[1:]:v for z,v in states.items()})


def distribution(groups,take,k,names=NAMES):
    check(len(groups)==2 and len(names)==len(groups[0][0]),"two matched blocks")
    a,b=[block(x,take,k) for x in groups]
    result=Counter()
    for ka,na in a.items():
        for kb,nb in b.items():
            label="".join("1" if i+j>=k else "0" for i,j in zip(ka,kb,strict=True))
            result[label]+=na*nb
    total=sum(result.values())
    success={n:sum(v for z,v in result.items() if z[i]=="1")/total for i,n in enumerate(names)}
    both={names[i]+"-"+names[j]:sum(v for z,v in result.items() if z[i]==z[j]=="1")/total
          for i in range(len(names)) for j in range(i+1,len(names))}
    return dict(counts=dict(result),total=total,reached=success,both=both,names=names,
                goal=k,take_each=take,all=result.get("1"*len(names),0)/total)


def run():
    base=ROOT/"data/review26/long.json"
    newer=ROOT/"data/review27/overnight.json"
    old=read(base)["arms"]
    rec=read(newer)
    current=rec["long"]["arms"]
    subjects=[[str(n) for n in range(start,start+24)] for start in (2319001,2319025)]
    timelines=[]
    final=[]
    for b,ids in enumerate(subjects,1):
        original=old[f"b{b}-v8"]
        methods=[original,current[f"graph-{b}-2"],current[f"graph-{b}-4"]]
        def points(m):
            return {s:v[0] for s,v in m["confirmations"].items()}
        check(points(original)==points(old[f"b{b}-v24"]) and
              points(methods[1])==points(old[f"b{b}-tile02"]),"identity")
        timelines.append([points(m) for m in methods])
        perf=[]
        for m in methods:
            q=m.get("per_seed",m.get("final_per_seed"))
            check(set(q)==set(ids) and not m.get("final",m)["joint_limit"]
                  and not m.get("final",m)["nonfinite"],"terminal coverage")
            perf.append([q[k][:2] for k in ids])
        final.append(perf)
    def sample(u,k):
        rows=[[[int(t.get(s,513)<=u) for t in methods] for s in ids]
              for ids,methods in zip(subjects,timelines,strict=True)]
        return distribution(rows,12,k)
    def metric(j,idx,n):
        return [[row[idx]*100/n for row in q[j]] for q in final]
    arms={}
    for i,name in enumerate(NAMES):
        def total(j):
            return sum(row[j] for r in final for row in r[i])
        overlap=[len(set(m[0])&set(m[i])) for m in timelines]
        arms[name]=dict(n=[len(m[i]) for m in timelines],common_v3=overlap,strict=total(0),fall=total(1),
                        strict_pp_vs_v3=summary(metric(0,0,960),metric(i,0,960)),
                        fall_pp_vs_v3=summary(metric(0,1,1152),metric(i,1,1152)))
    hand=[]
    for b in (1,2):
        z=rec["spin"]["arms"][f"train-{b}-independent"]["confirmations"]
        hand.append([[int(t is not None)] for t in z.values()])
    return dict(inputs=[sha(base),sha(newer)],graph=arms,t6={u:sample(u,6) for u in (384,448,512)},
                t7=sample(512,7),spin=distribution(hand,3,4,("spin5",)),
                scope="Finite recorded outcomes only. Twelve per block (hand three). No new experiments, times or population extrapolations.")


if __name__=="__main__":
    result=run()
    with Path(sys.argv[1]).open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print(result["t6"][512])
