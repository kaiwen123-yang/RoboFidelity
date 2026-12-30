"""Read-only matched counterfactuals from signed 128-to-256 pulse results.

Run on D54 with the project root as the sole argument. This is an after-the-fact
diagnostic with repeated identities and incomplete timing coverage.
"""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]

from tools import rf_scan30 as scan,rf_guard30 as g
from tools.rf_pool import check,sha,read
from robofidelity import guard30 as policy

ARMS=("draw","alert","opposite","fall","stall")


def signed(root,name):
    d=root/name
    reg=read(ROOT/f"data/review{name[-2:]}/{name}.json")
    check(reg==read(d/"registration.json") and sha(d/"plan.json")==reg["plan"],"batch")
    return d


def observe(d,arm):
    rec=g.receipt(d,arm)
    end=g.receipt(d,arm+"-report")
    check(rec["exact_prefix"] and end["screen"]["repeatable"],"repeatability")
    tr=g.DEV.relay.tracefile(d/"runs"/arm,rec)
    data=g.telemetry(d,arm)
    costs=read(d/"runs"/arm/"trace.json")["costs"]
    exams={u:g.rows(d,arm,u) for u in g.DEV.POINTS}
    for i,s in enumerate(g.IDS):
        z=str(s)
        v=data["history"][z]
        check(len(v)==512 and all(g.hash_log(a)==b["metrics"] for a,b in zip(v,tr[z],strict=True)),"history")
        if arm=="plain":
            start=None
        else:
            start,=[e["u"] for e in data["events"][z] if e["active"]]
            check(start in policy.CUTS,"pulse")
        check(len(costs)==512 and all(c["quota"][i]==(256 if start is not None and start<=t<start+64 else 128)
              for t,c in enumerate(costs)),"same dose")
        yield s,start,v,tr[z],{u:panel[s] for u,panel in exams.items()},rec["initial"][z]


def digest(rows):
    summary={}
    for label,test in (("all",lambda r:True),("low_flag",lambda r:r["low_flag"]),
                       ("fade_flag",lambda r:r["fade_flag"]),("no_flag",lambda r:not(r["low_flag"] or r["fade_flag"])),
                       ("low_observed",lambda r:r["low"]),("fade_observed",lambda r:r["fade"])):
        block=[r for r in rows if test(r)]
        if not block:
            summary[label]=dict(n=0)
            continue
        shifts={}
        for key in ("after64","final"):
            a,b=zip(*(r[key] for r in block),strict=True)
            shifts[key]=dict(strict_pp=sum(a)*100/(len(a)*960),fall_pp=sum(b)*100/(len(b)*1152),
                             better=sum(x>0 for x in a),worse=sum(x<0 for x in a),
                             win_no_more_falls=sum(x>0 and y<=0 for x,y in zip(a,b,strict=True)))
        summary[label]=dict(n=len(block),identities=len(set(r["seed"] for r in block)),**shifts)
    return summary


def matched_last(rows):
    """All final-decision identities. Uniform subsets have fixed size, no replacement."""
    from collections import Counter
    last=[r for r in rows if r["decision"]==448]
    n=len(last)
    check(n>0 and len(set(r["seed"] for r in last))==n,"distinct final identities")
    tables={}
    for i,name in enumerate(("strict","fall")):
        total=[Counter() for _ in range(n+1)]
        total[0][0]=1
        for j,r in enumerate(last):
            v=r["final"][i]
            for k in range(j+1,0,-1):
                for shift,count in total[k-1].items():
                    total[k][shift+v]+=count
        tables[name]=total
    result={}
    for key,test in (("low",lambda r:r["low_flag"]),("fade",lambda r:r["fade_flag"]),
                     ("either",lambda r:r["low_flag"] or r["fade_flag"])):
        group=[r for r in last if test(r)]
        size=len(group)
        card=dict(n=size,real_low=sum(r["low"] for r in group),real_fade=sum(r["fade"] for r in group))
        for i,name in enumerate(("strict","fall")):
            actual=sum(r["final"][i] for r in group)
            hist=tables[name][size]
            count=sum(hist.values())
            better=sum(v for x,v in hist.items() if (x>=actual if i==0 else x<=actual))
            card[name]=dict(change=actual,random_mean=sum(x*v for x,v in hist.items())/count,
                            subsets=count,uniform_as_good_or_better=better/count)
        result[key]=card
    return result


def diagnose(root):
    d=signed(root,"pulse29")
    ref=signed(root,"watch29")
    m=signed(root,"scan30")
    models=g.model(m,"forecast")
    old={s:(log,tr,x,init) for s,_,log,tr,x,init in observe(ref,"plain")}
    unique={}
    branches={}
    def values(x,u):
        return [x[u]["strict"]/960,x[u]["fall"]/1152]
    for arm in ARMS:
        for s,u,log,tr,x,init in observe(d,arm):
            v,b,a,binit=old[s]
            check(init==binit and b[:u]==tr[:u] and log[:u]==v[:u],"matched pre-treatment records")
            check(all(i["rng"]==j["rng"] for i,j in zip(b,tr,strict=True)),"common random stream")
            check(all(scan.aligned(a[t],x[t]) for t in x if t<=u),"same pre-treatment panels")
            key=s,u
            if key in unique:
                y,c=branches[key]
                check(tr==y and all(scan.aligned(c[t],x[t]) for t in x),"repeated branch disagreement")
                unique[key]["arms"].append(arm)
                continue
            branches[key]=tr,x
            flags=policy.warn(models,s,u,policy.history(v[:u]))
            y=policy.targets(values(a,u),values(a,u+64))
            def diff(t):return [x[t][f]-a[t][f] for f in ("strict","fall")]
            unique[key]=dict(seed=s,decision=u,arms=[arm],low_flag=flags["lost"],fade_flag=flags["fade"],
                             low=bool(y[0]),fade=bool(y[1]),after64=diff(u+64),final=diff(512))
    # Evaluate later warnings on changed paths, with no additional intervention in the next interval.
    changed=[]
    for (s,u),(trace,panel) in branches.items():
        for t in policy.CUTS:
            if t<u+64:
                continue
            changed.append((s,u,t,panel))
    samples=[]
    for arm in ARMS:
        log=g.telemetry(d,arm)["history"]
        for s,u,t,panel in changed:
            if arm!=unique[s,u]["arms"][0]:
                continue
            samples.append(dict(seed=s,u=t,x=policy.history(log[str(s)][:t]),
                                y=policy.targets(values(panel,t),values(panel,t+64))))
    check(len(samples)==len(changed),"later risk sample")
    refs={k:g.receipt(d,k)["trace"] for k in ARMS}
    rows=list(unique.values())
    check({r["seed"] for r in rows if r["decision"]==448}==set(old),"complete last decision")
    return dict(matched_last=matched_last(rows),scope="Observed 256 for 64 updates versus remaining at 128. Descriptive paired contrasts only.",
                formal_speedup=None,source_plans={a.name:sha(a/"plan.json") for a in (d,ref,m)},traces=refs,
                forecast=g.receipt(m,"forecast")["models"],reference=g.receipt(ref,"plain")["trace"],
                original=len(ARMS)*len(g.IDS),distinct=len(rows),identities=len(old),possible=len(old)*len(policy.CUTS),
                later_risk=policy.metrics(samples,models),all=digest(rows),
                by_time={str(t):digest([r for r in rows if r["decision"]==t]) for t in policy.CUTS},
                paired=sorted(rows,key=lambda r:(r["seed"],r["decision"])))


if __name__=="__main__":
    print(json.dumps(diagnose(Path(sys.argv[1]).resolve()),sort_keys=True,allow_nan=False))
