"""Pair signed CPU outcomes by training identity, exact disturbance and scenario. Never launches training."""
from __future__ import annotations
from pathlib import Path
import json
import math
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_review27 as stats, rf_cross02 as first, rf_shadow02 as second
from tools.rf_pool import check, read, sha
from tools.rf_reconcile26 import signature
from tools.rf_drift29 import receipt

GROUPS=(first.SEEDS[:12],first.SEEDS[12:])
FULL=(1<<192)-1
TRIALS=192
FIELDS=("success","unsafe")


def pack(flags):
    check(len(flags)==TRIALS and all(v in (0,1) for v in flags),"192 cases")
    return f"{sum(int(v)<<i for i,v in enumerate(flags)):048x}"


def raw(robot,z):
    """Bit i corresponds to world i%48 on development panel i//48."""
    check([r["result"]["scenario"] for r in z]==list(first.SCENES),"panel order")
    success=[]
    unsafe=[]
    costs=[]
    strength=[]
    timing=[]
    for p in z:
        r=p["result"]
        fail=p["failed_at"]
        check(len(r["hold"])==r["trials"]==len(fail)==len(p["strength"])==48 and r["step_ms"]==1,
              "native cases")
        ok=[k>=10 for k in r["hold"]]
        bad=[v>=0 for v in fail]
        check(sum(ok)==r["success"] and sum(bad)==r["unsafe"] and
              not any(a and b for a,b in zip(ok,bad,strict=True)),"outcomes")
        success+=ok
        unsafe+=bad
        costs.append(r["cumulative_reward"])
        strength+=p["strength"]
        timing+=fail
    check(all(math.isfinite(x) for x in costs+strength),"panel quantities")
    cutoff=(65,125) if robot=="g1" else (12,24)
    bins=[sum(x>h for h in cutoff) for x in strength]
    phases=(22,27) if robot=="g1" else (16,46)
    when=[sum(x>=(0, *phases)[i] and (i==2 or x<phases[i]) for x in timing) for i in range(3)]
    check(sum(when)==sum(unsafe),"first failure timing")
    result=dict(success=pack(success),unsafe=pack(unsafe),failed=when,reward=sum(costs)/4.)
    return result,(signature(strength),[pack([k==i for k in bins]) for i in range(3)])


def signed(root,name):
    d=root/name
    reg=read(d/"registration.json")
    end=read(d/"lanes-complete.json")
    check(sha(d/"plan.json")==reg["plan"]==end["plan"] and reg==read(ROOT/f"data/review02/{name}.json")
          and set(end["states"])==set(reg["jobs"]) and set(end["states"].values())=={"done"},
          "signed terminal "+name)
    db=d/"upload/verified.json"
    if db.is_file():
        x=read(db)
        check(x["plan"]==reg["plan"] and x["members"]==sha(d/"upload/members.json"),"release identity")
    return d,dict(source=reg["source"],plan=reg["plan"],terminal=sha(d/"lanes-complete.json"))


def collect(root,matched=False):
    """Require complete source arms. Technical replays remain paired inside an identity."""
    base,reg=signed(root,"cross02")
    owners={"cross02":reg}
    if matched:
        pair,owners["shadow02"]=signed(root,"shadow02")
    study={}
    for robot in first.ROBOTS:
        control=receipt(base,"control-"+robot)["results"]
        prior={}
        reference=None
        for k,z in control.items():
            row,info=raw(robot,z)
            if reference is None:
                reference=info
            check(reference==info,"control panel")
            prior[k]=row
        rows={}
        for s in first.SEEDS:
            anchor=receipt(base,f"train-{robot}-{s}-random")
            initial=anchor["initial"]
            rng={u:p["rng"] for u,p in anchor["points"].items()}
            trials={}
            for name in first.MODES+(second.ARMS if matched else ()):
                probe=name not in first.MODES
                d=pair if probe else base
                key=("" if probe else "train-")+f"{robot}-{s}-{name}"
                v=receipt(d,key)
                folder=d/"runs"/key
                check(v["job"]["arm"]==name and v["job"]["seed"]==s and v["job"]["robot"]==robot
                      and v["initial"]==initial and {u:p["rng"] for u,p in v["points"].items()}==rng,
                      "training identity")
                check(v["progress"]==sha(folder/"progress.json") and len(read(folder/"progress.json"))==512
                      and all(sha(folder/f"u{u}.pt")==rec["sha256"] for u,rec in v["points"].items()),
                      "training evidence")
                check(set(map(int,v["points"]))==set(first.POINTS),"checkpoint coverage")
                if not name.startswith("fixed"):
                    check(v["requests"]==sha(folder/"requests.bin") and v["inputs"]==sha(folder/"inputs.npz")
                          and v["work"]["steps"]==3276800 and v["work"]["fine"]==65536,"equal substeps")
                else:
                    check(v["work"]["steps"]==5242880//int(name[-1]),"fixed physics")
                outcome,profile=raw(robot,v["terminal"])
                check(profile==reference,"changed scenarios")
                row=dict(**outcome,time=v["train_s"],process=v["seconds"],steps=v["work"]["steps"],
                         proof=sha(d/f"receipts/{key}.json"))
                if probe:
                    check(v["audit_file"]==sha(folder/"probe.json") and v["probes"]["extra_steps"]==40960,
                          "probe coverage")
                    h=v["probes"]
                    row.update(extra=h["extra_steps"],probe_s=h["probe_s"],census_s=h["census_s"],
                               census_steps=h["census_steps"],changed=h["changed_termination"],
                               raw_energy=h["independent_squared_norm"],paired_energy=h["paired_squared_norm"])
                    if name=="neutral":
                        check(second.identical(v,anchor) and v["terminal"]==anchor["terminal"],"neutral trajectory")
                trials[name]=row
            rows[str(s)]=trials
        study[robot]=dict(cases=reference[0],bands=reference[1],basics=prior,per_identity=rows)
    return dict(owners=owners,matched=matched,panels=list(first.SCENES),study=study,formal_speedup=None)


def decode(h):
    n=int(h,16)
    check(len(h)==48 and 0<=n<=FULL and format(n,"048x")==h,"case mask")
    return n


def detail(rows,test,base,metric,bands):
    """Compare exactly paired events and preserve gross improvements and gross regressions."""
    def count(i,k):
        return decode(rows[str(i)][k][metric])
    def sample(k):
        return [[100*count(i,k).bit_count()/TRIALS for i in group] for group in GROUPS]
    evaluation=stats.summary(sample(base),sample(test))
    change=[]
    blocks=[]
    for group in GROUPS:
        now=[]
        for i in group:
            a,b=count(i,test),count(i,base)
            now.append((a&~b,b&~a))
        change+=now
        blocks.append(sum(a.bit_count()-b.bit_count() for a,b in now))
    def delta(mask):
        return sum((a&mask).bit_count()-(b&mask).bit_count() for a,b in change)
    effects=[a.bit_count()-b.bit_count() for a,b in change]
    gains=sum(a.bit_count() for a,_ in change)
    losses=sum(b.bit_count() for _,b in change)
    check(math.isclose(evaluation["estimate"],(gains-losses)*100/(TRIALS*len(change)),abs_tol=1e-12),
          "case sum")
    panel=[delta(((1<<48)-1)<<(48*i)) for i in range(4)]
    total=gains-losses
    strata=[delta(decode(z)) for z in bands]
    check(sum(blocks)==sum(strata)==sum(panel)==total,"stratum and panel counts")
    rate=[(total-d)*100/((len(effects)-1)*TRIALS) for d in effects]
    return dict(pp=evaluation,additional=gains,removed=losses,net=total,by_block=blocks,by_panel=panel,by_band=strata,
                higher_equal_lower=[sum(x>0 for x in effects),effects.count(0),sum(x<0 for x in effects)],
                drop_one_range_pp=[min(rate),max(rate)])


def summarize(data):
    result={}
    for robot,d in data["study"].items():
        raw_rows=d["per_identity"]
        check(set(raw_rows)==set(map(str,first.SEEDS)),"identity coverage")
        strata=list(map(decode,d["bands"]))
        check(sum(v.bit_count() for v in strata)==TRIALS and strata[0]|strata[1]|strata[2]==FULL,"bands")
        rows={s:{**v,**d["basics"]} for s,v in raw_rows.items()}
        expected=set(first.MODES+(second.ARMS if data["matched"] else ()))
        check(all(set(x)==expected for x in raw_rows.values()),"methods")
        table={}
        for arm in sorted(expected):
            z=[v[arm] for v in raw_rows.values()]
            totals={k:sum(decode(v[k]).bit_count() for v in z) for k in FIELDS}
            split=[[mask.bit_count()*len(z),*[sum((decode(v[k])&mask).bit_count() for v in z)
                                                  for k in FIELDS]] for mask in strata]
            times=[sum(v["failed"][i] for v in z) for i in range(3)]
            check(sum(times)==totals["unsafe"],"failure periods")
            table[arm]=dict(**totals,cases=len(z)*192,bands=split,when=times,
                train_s=sum(v["time"] for v in z),sum_process_s=sum(v["process"] for v in z),
                physics=sum(v["steps"] for v in z),extra=sum(v.get("extra",0) for v in z),
                audit=sum(v.get("census_steps",0) for v in z),probe_s=sum(v.get("probe_s",0) for v in z))
        comparisons=[("signed","random"),("signed","physical"),("signed","mixed"),("signed","reverse"),
                     ("stable","mixed"),("mixed","random"),("physical","random"),("signed","fixed1"),
                     ("mixed","fixed1"),("fixed1","fixed2"),("fixed1","zero"),("physical","fixed1")]
        if robot=="g1":
            comparisons.extend([("fixed1","ankle"),("physical","ankle"),("signed","ankle")])
        if data["matched"]:
            comparisons.extend([("paired",k) for k in
                ("independent","random","physical","mixed","fixed1","negative","signed","conservative")])
            comparisons.extend([("conservative","mixed"),("neutral","random")])
        differences={}
        for a,b in comparisons:
            v={k:detail(rows,a,b,k,d["bands"]) for k in FIELDS}
            if b in expected:
                def times(k):
                    return [[rows[str(i)][k]["time"] for i in g] for g in GROUPS]
                v["time_ratio"]=stats.summary(times(b),times(a),"ratio")
            differences[a+"-vs-"+b]=v
        result[robot]=dict(identities=len(raw_rows),cases_per_identity=192,totals=table,contrasts=differences,
            controls_once={k:{key:decode(row[key]).bit_count() for key in FIELDS} for k,row in d["basics"].items()},
            formal_speedup=None)
    return result


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--matched",action="store_true")
    p.add_argument("--from-evidence",action="store_true")
    a=p.parse_args()
    if a.from_evidence:
        obj=read(a.root)
    else:
        obj=collect(a.root,a.matched)
    check(a.matched==obj["matched"],"selected study")
    print(json.dumps(dict(evidence=obj,summary=summarize(obj)),ensure_ascii=False,sort_keys=True,allow_nan=False))
