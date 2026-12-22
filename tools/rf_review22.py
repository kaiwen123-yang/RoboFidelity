"""Reconstruct paired Go2 contrasts from the compact 22 December snapshot. No training."""
from collections import Counter, defaultdict
from math import fsum
from pathlib import Path
from statistics import mean
import json
import random

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/review22"


def arm(t):
    return t["name"].split("-")[-1]


def kind(t):
    k=arm(t)
    if k in ("high","fine"):return "high"
    if k in ("coarse","low"):return "low"
    if k.startswith("N_") or k=="loose":return "tolerance"
    return "other"


def confirmed(r):
    return next((64*(j+1) for j in range(1,8) if r[j][2] and r[j-1][2]),0)


def by_seed(waves,metric):
    rows=defaultdict(list)
    for t in waves:
        for s,r in t["records"].items():rows[s].append(metric(r))
    return {s:mean(v) for s,v in rows.items()}


def interval(values):
    # Descriptive percentile intervals. The unit is the parent seed, not an evaluation episode.
    gen=random.Random(221226)
    n=len(values)
    draws=sorted(fsum(gen.choices(values,k=n))/n for _ in range(10000))
    return dict(mean=mean(values),p025=draws[250],p975=draws[9749])


def pair(treat,base):
    def estimate(metric):
        a,b=by_seed(treat,metric),by_seed(base,metric)
        same=sorted(a.keys()&b.keys())
        assert same
        values=[a[k]-b[k] for k in same]
        return dict(seeds=len(same),treatment=mean(a[k] for k in same),reference=mean(b[k] for k in same),
                    paired_pp=interval(values))
    return dict(score=estimate(lambda r:100*r[-1][0]/960),qualified=estimate(lambda r:100*int(bool(confirmed(r)))),
                fall=estimate(lambda r:100*r[-1][1]/1152))


def families(waves):
    fine=[t for t in waves if kind(t) in ("high","tolerance")]
    step=[t for t in waves if kind(t) in ("low","other")]
    return pair(step,fine)


def describe(waves):
    rows=[r for t in waves for r in t["records"].values()]
    q=[confirmed(r) for r in rows]
    hires=sum(bool(v) for v in q)
    late=q.count(512)
    risk=[r for r in rows if not 0<confirmed(r)<=384]
    zero=[r for r in risk if r[5][0]==0]
    return dict(waves=len(waves),policies=len(rows),seeds=len({s for t in waves for s in t["records"]}),
        single_by_point=[sum(r[i][2] for r in rows) for i in range(8)],
        confirmed_by_point=[sum(0<v<=u for v in q) for u in range(64,513,64)],
        new_at_512=late,last_interval_vs_average=8*late/hires,
        not_confirmed_at_384=len(risk),zero_at_384=len(zero),
        later_qualified_despite_zero=sum(bool(confirmed(r)) for r in zero))


def cost(waves):
    # Real process seconds charged for running all 512 updates and eight E12 passes.
    # No early departure, asynchronous cost extrapolation, or charging time from a different arm.
    subset=lambda k:[t for t in waves if kind(t)==k]
    summary={}
    for k in ("high","low"):
        group=subset(k)
        assert all(not t["reused_eval"] for t in group)
        scores=by_seed(group,lambda r:int(bool(confirmed(r))))
        assert len(scores)==len(group)*8 and sum(scores.values())>0
        train=fsum(t["train_s"] for t in group)
        outside=fsum(t["eval_s"] for t in group)
        m=sum(scores.values())
        summary[k]=dict(names=[t["name"] for t in group],policies=len(scores),qualified=m,train_s=train,
            eval_s=outside,train_per_qualified=train/m,all_per_qualified=(train+outside)/m,
            final_single=sum(r[7][2] for t in group for r in t["records"].values()))
    hi,lo=summary["high"],summary["low"]
    return dict(arms=summary,paired=pair(subset("low"),subset("high")),
                train_saving_pct=100*(1-lo["train_s"]/hi["train_s"]),
                total_per_qualified_ratio=lo["all_per_qualified"]/hi["all_per_qualified"])


def calculate(data):
    assert data["steps"]==list(range(64,513,64))
    groups=defaultdict(list)
    for w in data["waves"]:
        groups[w["source"]].append(w)
        assert len(w["records"])==8 and all(len(x)==8 for x in w["records"].values())
    a,b,c,d,e=[groups[k]for k in ("six","stages18","behave18","balance20","joint20")]
    assert list(map(len,(a,b,c,d,e)))==[6,8,41,15,12]
    duplicates=Counter(w["actors"] for w in data["waves"])
    assert sorted(duplicates.values())==[1]*78+[2]*2
    for t in e:
        if arm(t)=="joint":
            twin=next(r for r in e if r["name"]==t["name"].replace("joint","gray"))
            assert twin["actors"]==t["actors"] and twin["records"]==t["records"]
    unique=[w for w in e if arm(w)!="joint"]
    orig=c[:39]+d[:14]
    first=c[:26]
    guards={}
    for phase,units in (("selection",first),("new_block",c[26:35]),("combined",c[:35])):
        def take(k):
            return [t for t in units if arm(t)==k]
        variants=("high","L_guard","L_random","N_guard","N_random","L_event","N_event")
        guards[phase]=dict(
            outcomes={k:describe(take(k)) for k in variants},
            against_random={k:pair(take(k+"_guard"),take(k+"_random")) for k in ("N","L")},
            against_high={k:pair(take(k+"_guard"),take("high")) for k in ("N","L")})
    direct=[w for w in first if arm(w)=="coarse"]
    refs=[w for w in first if arm(w)=="high"]
    history=a+b+orig+unique
    latest=a+b+c+d+unique
    assert sum(len(t["reused_eval"]) for t in b)==20
    return dict(scope="D54. Paired by seed within cohort. Category means average arms within seed first. "
                      "Mixed families cannot borrow the time of the all-coarse treatment.",
        historical=describe(history),current=describe(latest),guards=guards,
        old_three_including_layout_repeats=describe(orig+e),
        families=dict(first_39=families(c[:39]),first_two_53=families(orig),third_12=families(e),
            historical_65=families(orig+e),historical_63_unique=families(orig+unique),
            current_66_unique=families(c+d+unique)),
        c01_c02=cost(first),with_early_six=cost(a+first),
        same_coarse_arm_extra_references=pair(direct,[t for t in first if kind(t) in ("high","tolerance")]),
        loose_against_high=pair([t for t in first if arm(t)=="loose"],refs),
        by_block={k:cost([t for t in first if t["name"].startswith(k+"-")]) for k in ("c01","c02")})


if __name__=="__main__":
    if not __debug__:raise ValueError("assertions required")
    report=calculate(json.loads((DATA/"counts.json").read_bytes()))
    print(json.dumps(report,sort_keys=True,allow_nan=False,indent=2))
