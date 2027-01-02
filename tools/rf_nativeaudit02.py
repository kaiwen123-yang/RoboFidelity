"""Recheck a completed native age from policy files, decisions and raw panels without rerunning physics."""
from __future__ import annotations

from collections import Counter
import argparse
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_native02 as study,rf_review27 as stats
from tools.rf_drift29 import receipt
from tools.rf_pool import read,check,sha

ROLES=study.model.ARMS
POINTS=("16","32")
FIELDS=("success","risk","limit")
PAIRINGS=(("signed","random"),("signed","physical"),("signed","mixed"),("signed","reverse"),
          ("stable","mixed"),("physical","random"),("mixed","random"),("magnitude","random"))


def hand_masks(scores):
    """Use the signed supported angle, never the angle over all frames or its absolute value."""
    fields=("drop","hold","limited","support_yaw","tip_changes")
    rows=[]
    for p,r in zip(study.PANELS,scores,strict=True):
        check(r["scenario"]==p and r["judge_ms"]==1. and r["task"]=="spin","LEAP judge")
        study.sim.grip.baseline.validate_panel(r)
        for drop,held,limit,angle,tips in zip(*(r["per_case"][f] for f in fields),strict=True):
            check(math.isfinite(angle),"finite spin")
            flags=(bool(drop),held<10,bool(limit),angle<math.pi,tips<2)
            rows.append((not any(flags),bool(drop),bool(limit),flags))
    check(len(rows)==64,"two panels")
    # Preserve all combinations. Summing marginal failure counts would double-count cases.
    flags=Counter(sum((1<<i)*int(v) for i,v in enumerate(q[3])) for q in rows)
    return [sum(int(x[i])<<j for j,x in enumerate(rows)) for i in range(3)],dict(sorted(flags.items()))


def dog_masks(raw):
    import numpy as np
    check(raw["out_of"]==60 and raw["worlds"]==72 and len(raw["reason"])==72,"Go2 case count")
    good=np.unpackbits(np.frombuffer(bytes.fromhex(raw["mask"]),dtype="u1"))
    tags=np.unpackbits(np.frombuffer(bytes.fromhex(raw["flags"]),dtype="u1").reshape(8,7),axis=0)
    check(np.array_equal(good,tags.all(1)) and not good[60:].any(),"retained stop flags")
    why=raw["reason"]
    success=sum(int(v)<<i for i,v in enumerate(good[:60]))
    extra=[sum(int(bool(v&b))<<i for i,v in enumerate(why)) for b in (1,2)]
    causes=Counter(sum(int(not flag)<<i for i,flag in enumerate(row)) for row in tags[:60])
    return [success,*extra],dict(sorted(causes.items()))


def collect(root,batch,age):
    robot=study.BATCHES[batch][0]
    d=root/batch
    reg=read(ROOT/f"data/review02/{batch}.json")
    check(reg==read(d/"registration.json") and reg["plan"]==sha(d/"plan.json") and
          age in study.AGES[robot],"signed registration")
    k=f"summary-{age}"
    z=receipt(d,k)
    check(z["job"]==reg["jobs"][k] and read(d/f"state/{k}.json")["state"]=="done","closed age")
    summary=json.loads(json.dumps(study.summary(d,z["job"]),allow_nan=False))
    check(all(z[q]==v for q,v in summary.items()),"native summary")
    output={}
    for name in z["job"]["after"]:
        r=receipt(d,name)
        j=r["job"]
        check(j==reg["jobs"][name] and j["age"]==age and j["robot"]==robot,"paired source")
        deep=study.pair(d,j)
        check(deep["arms"]==r["arms"],"raw state, learning and assignment")
        sub={}
        for key in j["needs"]:
            v=receipt(d,key)
            arm=v["job"]["arm"]
            masks={}
            criteria={}
            for u in POINTS:
                raw=v["points"][u]["score"]["detail"]["raw"]
                values,failures=hand_masks(raw) if robot=="hand" else dog_masks(raw)
                check([x.bit_count() for x in values]==r["arms"][arm]["scores"][u],"scene flags")
                masks[u]=[hex(x) for x in values]
                criteria[u]={str(t):x for t,x in failures.items()}
            sub[arm]=dict(events=masks,reasons=criteria,train_s=r["arms"][arm]["train_s"],
                          judge_s=r["arms"][arm]["judge_s"],used=r["arms"][arm]["used"],
                          sha256=sha(d/f"receipts/{key}.json"),steps=v["substeps"])
        seed=str(j["seed"])
        check(str(j["future"]) not in output.setdefault(seed,{}) and j["order"]==j["future"] and
              set(sub)==set(ROLES),"unique draws")
        output[seed][str(j["future"])]=sub
    groups=[list(study.study.GO)] if robot=="go" else list(study.sim.grip.BLOCKS.values())
    check(set(output)==set(map(str,study.study.SEEDS[robot])) and
          all(set(x)=={"0","1"} for x in output.values()),"both complete draws")
    keys=("drop","hold","limit","support_yaw","changes") if robot=="hand" else (
          "full","before","settled","speed","progress","position","exchange")
    return dict(age=age,batch=batch,plan=reg["plan"],robot=robot,receipt=sha(d/f"receipts/{k}.json"),
                groups=groups,denominators=list(study.rule.PANEL[robot]),roles=output,
                criteria_bit_order=keys,field_order=FIELDS,scope="Native PPO continuation, no device timing claim.")


def summarize(data):
    groups=data["groups"]
    rows=data["roles"]
    ids=[s for group in groups for s in group]
    check(len(ids)==len(set(ids))==len(rows),"distinct identities")
    def bits(s,d,a,u,i):
        result=int(rows[str(s)][str(d)][a]["events"][u][i],16)
        check(0<=result<1<<data["denominators"][i],"panel domain")
        return result
    def value(s,a,u,i):
        return sum(bits(s,d,a,u,i).bit_count() for d in (0,1))
    def groups_of(a,u,i):
        return [[100*value(s,a,u,i)/(2*data["denominators"][i]) for s in g] for g in groups]
    totals={}
    for name in ROLES:
        totals[name]={}
        for u in POINTS:
            counts=Counter()
            for s in ids:
                for d in ("0","1"):
                    counts.update(rows[str(s)][d][name]["reasons"][u])
            correct=sum(value(s,name,u,0) for s in ids)
            check(counts["0"]==correct and sum(counts.values())==2*len(ids)*data["denominators"][0],
                  "failure breakdown")
            totals[name][u]=dict(counts=[sum(value(s,name,u,i) for s in ids) for i in range(3)],
                identity_groups=[sum(value(s,name,u,0) for s in g) for g in groups],
                reasons=dict(counts),only_angle=counts["8"] if data["robot"]=="hand" else None)
        totals[name]["sum_train_s"]=sum(draw[name]["train_s"] for seed in rows.values() for draw in seed.values())
    paired={}
    for a,b in PAIRINGS:
        tab={}
        for u in POINTS:
            for i,field in enumerate(FIELDS):
                across=[]
                plus=minus=0
                delta=[]
                for s in ids:
                    pair=[]
                    for d in range(2):
                        x,y=bits(s,d,a,u,i),bits(s,d,b,u,i)
                        plus+=(x&~y).bit_count()
                        minus+=(y&~x).bit_count()
                        pair.append(x.bit_count()-y.bit_count())
                    delta.append(sum(pair))
                    across.append(pair)
                effect=stats.summary(groups_of(b,u,i),groups_of(a,u,i))
                check(sum(delta)==plus-minus and math.isclose(effect["estimate"],
                      (plus-minus)*100./(2*len(ids)*data["denominators"][i]),abs_tol=1.e-10),"count consistency")
                tab[u+"-"+field]=dict(effect=effect,new=plus,removed=minus,
                    by_draw=list(map(sum,zip(*across))),both_higher=sum(min(w)>0 for w in across),
                    both_lower=sum(max(w)<0 for w in across),opposite_signs=sum(x*y<0 for x,y in across),
                    higher_equal_lower=[sum(q>0 for q in delta),delta.count(0),sum(q<0 for q in delta)])
        paired[a+"-vs-"+b]=tab
    return dict(totals=totals,pairs=paired,formal_speedup=None)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("batch",choices=tuple(study.BATCHES))
    p.add_argument("age",type=int)
    a=p.parse_args()
    z=collect(a.root,a.batch,a.age)
    print(json.dumps(dict(data=z,summary=summarize(z)),ensure_ascii=False,sort_keys=True,allow_nan=False))
