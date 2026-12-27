"""Separate per-identity drift, replay pressure, and timing for the completed guarded route comparison."""
from pathlib import Path
import sys
import json

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_review27 as raw,rf_route27 as study,rf_relay26 as training
from tools.rf_pool import check,sha


def compare(ref,test):
    check(len(ref)==24 and ref.keys()==test.keys(), "training inputs")
    fields=set(ref[min(ref)][0])
    observed={k:[0]*12 for k in fields}
    for s in sorted(ref):
        check(len(ref[s])==len(test[s])==12,"updates")
        for i,(left,right) in enumerate(zip(ref[s],test[s],strict=True)):
            check(left.keys()==right.keys()==fields,"signals")
            for k in fields:
                observed[k][i]+=int(left[k]==right[k])
    return dict(first=training.mismatch(ref,test),matching=observed)


def verify(base):
    r=raw.Batch(base,"route27")
    p={}
    sets={}
    for i in (1,2):
        for name in study.MODES:
            key=f"probe-{i}-{name}"
            q=r.receipt(key)
            check(q["eligible"] and q["job"]["seeds"]==list(training.IDS) and len(q["costs"])==12,"traces")
            z=q["costs"]
            check(sum(d["high"] for d in z)==1179648 and
                  sum(d["replayed" if name=="general" else "attempts"] for d in z)==188743680,"clock")
            counts={k:sum(d[k] for d in z) for k in ("general","replayed","high","both","general_actions")}
            counts["cap"]=sum(d["reasons"]["4"] for d in z)
            counts["launches"]=sum(m["launches"] for d in z for m in d["tier"].values())
            counts["padding"]=sum(m.get("padding",0) for d in z for m in d["tier"].values())
            check(all(sum(m["requested"] for m in d["tier"].values())==d["general"] for d in z),"tier census")
            check(sets.setdefault(name,counts)==counts,"work changed across repeats")
            p[key]=q
    sel=study.choose(p)
    recorded=r.receipt("selection")
    check({k:recorded[k] for k in sel}==sel,"selection")
    valid={k:r.receipt("restore-"+k)["eligible"] for k in ("strict","seven")}
    order={}
    clocks={}
    for name in study.MODES:
        entries=[p[f"probe-{i}-{name}"] for i in (1,2)]
        diff=compare(*(e["trajectory"] for e in entries))
        order[name]=diff["first"]
        check((not order[name])==sel["tests"][name]["same"],"unexpected repetition")
        clocks[name]={field:[z[field] for z in entries] for field in ("loop_s","inside_s","seconds","warnings")}
    layouts={}
    for comp in ("strict-two","seven-small","seven-two","general"):
        ref="seven-small" if comp=="seven-two" else "strict-small"
        v=[compare(p[f"probe-{i}-{ref}"]["trajectory"],p[f"probe-{i}-{comp}"]["trajectory"]) for i in (1,2)]
        check(v[0]==v[1],"order effect")
        layouts[ref+"_to_"+comp]=v[0]
    for k,x in clocks.items():
        x["over_general"]={j:sum(x[j])/sum(clocks["general"][j]) for j in ("loop_s","inside_s","seconds")}
    return dict(verified=r.info(),clock=clocks,per_order=sets,drift=layouts,repeat_first=order,
                selection=sel["selected"],restored=valid,inputs=sha(ROOT/"data/review27/kernels-results.json"),
                scope="12 updates per identity. Clocks include different overheads. Changed tolerances are not paired physics.")


if __name__=="__main__":
    d=verify(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("x",encoding="utf8",newline="\n") as f:
        json.dump(d,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    for k,v in d["clock"].items():
        print(k,v["over_general"],d["per_order"][k])
