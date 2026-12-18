"""Offline reconstruction of same-budget multi-order results. Uses only Python stdlib."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics as stats
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from tools.rf_gain_queue import tasks,UNSEEN
from tools.rf_world_state import check,load,save,digest,key,DEV,TEST,STARTS

BASE=ROOT/"data/gain"
RANDOM=("rnd0","rnd1","rnd2","rnd3")
OLD=("force","speed","event","td","energy","signed")
NEW=("first","mean","stable","physics","additive","joint","guard")
ON=(*OLD,*NEW,"shuffled")
ARM=(*ON,*RANDOM,"high","low")
CLOSED=(*ON,"rnd0","high","low")
WINDOWS={2:[64,224],3:[160,288,352]}
EPS=1.e-8


def read_bundle(folder,scope):
    name="gain-"+scope
    info=load(BASE/"bundles"/(name+".json"))
    path=folder/(name+".zip")
    check(digest(path)==info["sha256"] and path.stat().st_size==info["size"],"evidence sha")
    files={}
    with zipfile.ZipFile(path) as z:
        check(len(set(z.namelist()))==len(z.namelist())==info["files"],"member count")
        hashes={f:hashlib.sha256(z.read(f)).hexdigest() for f in z.namelist()}
        for path in hashes:files[path]=json.loads(z.read(path))
    for pin in ("design.json","models/gain.json"):
        check(hashes[pin]==digest(BASE/pin),"model or design drift")
    plan=files["design.json"]
    check(set(plan["fit_orders"]).isdisjoint(plan["test_orders"]) and
          set(plan["dev"]).isdisjoint(plan["test"]),"leakage")
    for f,h in plan["inputs"].items():check(digest(ROOT/f)==h,"input changed")
    mdl=files["models/gain.json"]
    check(mdl["dev"]==list(DEV) and mdl["orders"]==plan["fit_orders"] and
          mdl["rules"]==digest(ROOT/"tools/rf_gain_rules.py") and mdl["source"]==digest(ROOT/"tools/rf_gain_fit.py")
          and mdl["labels"]==digest(BASE/"labels.json"),"fit")
    roles=("collect","labels","hold","score") if scope=="evaluation" else ("closed",)
    for kind in roles:
        folder="receipts" if kind=="collect" else kind
        index=files[kind+".json"]
        check(index==load(BASE/(kind+".json")) and not index["failed"] and
              index["design"]==hashes["design.json"],"queue")
        jobs=tasks("score" if kind=="hold" else kind)
        check({key(*v) for v in jobs}==set(index["records"]),"missing cases")
        for s,u,p in jobs:
            case=key(s,u,p)
            label=folder+"/"+case+".json"
            f=files[label]
            check(index["records"][case]==hashes[label] and (s,u,p)==(f["seed"],f["update"],f["panel"])
                  and f["design"]==hashes["design.json"],"case")
            if kind=="collect":
                check(f["source"]==plan["inputs"]["tools/rf_world_state.py"] and f["probe_actions"]==2560 and
                      f["parent_repeats"]==320 and not f["warnings"] and not f["trial"] and
                      f["checkpoint"]==plan["checkpoints"][str(s)][str(u)],"physics")
                continue
            check(f["source"]==digest(ROOT/f"tools/rf_gain_{kind}.py"),"worker drift")
            if kind=="labels":
                check(f["parent"]==load(ROOT/"data/worlds/states.json")["records"][case],"development input")
            else:
                check(f["receipt"]==load(BASE/"collect.json")["records"][case],"test input")
            if kind in ("closed","score"):check(f["model"]==hashes["models/gain.json"],"model")
            starts=WINDOWS[p] if kind=="closed" else STARTS
            check([(r["start"],r["axis"]) for r in f["blocks"]]==[(j,k) for j in starts for k in ("L","N")],
                  "unpaired block")
    return files


def bits(encoded):
    raw=bytes.fromhex(encoded)
    check(len(raw)==64,"bitmap length")
    result=[int.from_bytes(raw[j:j+2],"big") for j in range(0,64,2)]
    check(all(n.bit_count()==4 for n in result),"not 4 of 16")
    return result


def metric(rows,name,idx=0):
    return [row["metrics"][name][idx] for row in rows]


def gain(a,b):
    x,y=stats.mean(a),stats.mean(b)
    return (x-y)/(x+y+1.e-16)


def expected(rows,name):
    return stats.mean(metric(rows,name))


def rms(v):
    return 100*math.sqrt(stats.mean(v))


def avg(v):
    return stats.mean(v) if v else None


def classify(observations):
    votes=[];positives=[];negatives=[];seeds=defaultdict(list);strong=[]
    for seed,truth,guess in observations:
        if abs(truth)<=EPS:continue
        right=.5 if guess==0 else float(truth*guess>0)
        votes.append(right)
        if abs(truth)>.01:strong.append(right)
        seeds[seed].append(right)
        (positives if truth>0 else negatives).append(right)
    return dict(n=len(votes),improve=len(positives),worse=len(negatives),accuracy=avg(votes),
                balanced=.5*(avg(positives)+avg(negatives)) if positives and negatives else None,
                by_seed={k:avg(v) for k,v in seeds.items()},strong_n=len(strong),strong_accuracy=avg(strong))


def swaps(seed,hold,score,storage):
    rows=hold["orders"]
    base=metric(rows,"rnd0")
    check(len(hold["pairs"])==len(score["swap"])==8,"factorials")
    home=bits(score["whole"]["rnd0"])
    seen=set()
    for pair,pred in zip(hold["pairs"],score["swap"],strict=True):
        j,a,b,c,d=pair
        check(pair==pred["pair"] and j//4 not in seen and len({a,b,c,d})==4,"same exchange")
        seen.add(j//4)
        check(all(0<=i<16 and bool(home[j]&(1<<(15-i)))==selected for i,selected in
                  ((a,True),(b,False),(c,True),(d,False))),"selection identity")
        va,vb,vab=[metric(rows,f"{j}{s}") for s in ("a","b","ab")]
        total=gain(base,vab)
        for ix,v in enumerate((va,vb)):
            actual=gain(base,v)
            for method,values in pred["marginal"].items():
                storage["scores"][method].append((seed,actual,values[ix]))
            left=gain(base[:3],v[:3]);right=gain(base[3:],v[3:])
            storage["scores"]["first_to_last_three"].append((seed,right,gain(base[:1],v[:1])))
            storage["scores"]["three_to_last_three"].append((seed,right,left))
            storage["one"].append([gain([a],[b]) for a,b in zip(base,v)])
        storage["scores"]["joint_double"].append((seed,total,pred["joint_two"]))
        x,y,z,h=map(stats.mean,(va,vb,vab,base))
        storage["nonlinear"].append((h-x,h-y,h-z,z-x-y+h))


def distribution(rows,methods):
    summary={}
    for method in methods:
        raw=[r["metrics"][method] for r in rows]
        errs=[rms([cost[0] for cost in cell]) for cell in raw]
        check(all(math.isfinite(y) and y>=0 for cell in raw for c in cell for y in c),"invalid error")
        summary[method]=dict(median_rms_pct=stats.median(errs),
            mean_d=stats.mean(stats.mean(v[0] for v in cell) for cell in raw),
            mean_d_by_seed={str(s):stats.mean(stats.mean(v[0] for v in c) for c,r in zip(raw,rows)
                                             if r["seed"]==s) for s in TEST},
            median_kl=stats.median(stats.mean(v[1] for v in cell) for cell in raw),
            median_to_H_pct=stats.median(rms([v[2] for v in cell]) for cell in raw),
            by_seed={str(s):stats.median(x for x,r in zip(errs,rows) if r["seed"]==s) for s in TEST},
            by_update={str(u):stats.median(x for x,r in zip(errs,rows) if r["update"]==u) for u in UNSEEN})
    return summary


def paired(rows,left,right):
    diff=[];delta_kl=[];halves=[];wins=[];vs_h=[];squared=[]
    for r in rows:
        a=r["metrics"][left];b=r["metrics"][right]
        costs=[i[0]-j[0] for i,j in zip(a,b,strict=True)]
        delta=stats.mean(costs)
        squared.append(delta)
        diff.append(rms([v[0] for v in a])-rms([v[0] for v in b]))
        delta_kl.append(stats.mean(i[1]-j[1] for i,j in zip(a,b)))
        halves.append((stats.mean(costs[:3]),stats.mean(costs[3:])))
        wins.append(sum(k<0 for k in costs))
        vs_h.append(stats.mean(i[2]-j[2] for i,j in zip(a,b)))
        check(abs(delta)<1.e-13 or delta*diff[-1]>0,"direction")
    return dict(wins=sum(x<0 for x in diff),losses=sum(x>0 for x in diff),ties=diff.count(0.),
                median_diff_pp=stats.median(diff),kl_wins=sum(x<0 for x in delta_kl),
                mean_delta_d=stats.mean(squared),
                leave_one_out_mean_d={str(s):stats.mean(v for v,r in zip(squared,rows) if r["seed"]!=s) for s in TEST},
                vs_H_wins=sum(x<0 for x in vs_h),both_halves=sum(a<0 and b<0 for a,b in halves),
                half_flip=sum(a*b<0 for a,b in halves),all_six=wins.count(6),
                by_seed={str(s):stats.median(v for v,r in zip(diff,rows) if r["seed"]==s) for s in TEST},
                leave_one_out={str(s):stats.median(v for v,r in zip(diff,rows) if r["seed"]!=s) for s in TEST})


def summarize(files,closed=None):
    plan=files["design.json"]
    out=dict(schema="rf.gain.summary.v1",fit=plan["fit_orders"],orders=plan["test_orders"],axes={})
    for axis in ("N","L"):
        storage=dict(scores=defaultdict(list),one=[],nonlinear=[])
        windows=[];paths=[];post=[];line=[];constant=Counter();additional=defaultdict(list)
        signals=defaultdict(list)
        for seed,u,p in tasks("score"):
            name=key(seed,u,p)+".json"
            x=[r for r in files["score/"+name]["blocks"] if r["axis"]==axis]
            y=[r for r in files["hold/"+name]["blocks"] if r["axis"]==axis]
            first={}
            for r,h in zip(x,y,strict=True):
                check(r["start"]==h["start"] and r["prefix_check"]==13,"window")
                first[r["start"]]=r
                check(set(r["whole"])==set(ARM)-{"high","low"},"plan coverage")
                for v in r["whole"].values():bits(v)
                for b in (r,h):
                    check([z["order"] for z in b["orders"]]==plan["test_orders"],"order")
                for a,b in zip(r["orders"],h["orders"],strict=True):
                    check(set(a["metrics"])==set(ARM),"method")
                    check(all(a["metrics"][m][:2]==b["metrics"][m] for m in ("low","high","rnd0")),"separate replay")
                swaps(seed,h,r,storage)
                values={m:[z["metrics"][m] for z in r["orders"]] for m in ARM}
                values["random"]=[[stats.mean(values[m][i][j] for m in RANDOM) for j in range(4)] for i in range(6)]
                windows.append(dict(seed=seed,update=u,metrics=values))
                constant["fallback"]+=r["fallback"]
                constant["selector_s"]+=r["score_s"]
                # Each contrast is predicted before seeing outcome scores. Group first-half winner is hindsight.
                for method in ON:
                    line.append((seed,gain(metric(r["orders"],"rnd0"),metric(r["orders"],method)),
                                 r["predicted_gain"][method]))
                cost=lambda method,side:stats.mean(values[method][i][0] for i in side)
                best=min((*ON,*RANDOM),key=lambda m:cost(m,range(3)))
                post.append((cost(best,range(3))<cost("event",range(3)),cost(best,range(3,6))<cost("event",range(3,6))))
            if closed is None:continue
            for r in closed["closed/"+name]["blocks"]:
                if r["axis"]!=axis:continue
                check(set(r["arms"])==set(CLOSED) and r["orders"]==plan["test_orders"],"closed controls")
                values={}
                for m,a in r["arms"].items():
                    check(a["fine"]==(512 if m=="high" else 0 if m=="low" else 128),"closed quota")
                    if m not in ("high","low"):
                        check(bits(a["mask"])[0]==bits(first[r["start"]]["whole"][m])[0],"closed start")
                    check(len(a["metrics"])==6,"closed orders")
                    values[m]=a["metrics"]
                    additional[m].append(a["seconds"]/32*1000)
                    signals[m].append((a["speed_mae"],a["falls"],a["limits"],a["terminal_xy_m"]))
                paths.append(dict(seed=seed,update=u,metrics=values))
        check(len(windows)==120 and len(storage["one"])==1920,"test size")
        factors=storage["nonlinear"]
        useful=[z for a,b,z,e in factors if a>0 and b>0]
        inter=dict(count=len(factors),both_help=len(useful),joint_hurt=sum(v<0 for v in useful),
            wrong_sign=sum((a+b)*z<0 for a,b,z,e in factors),
            interaction_larger=sum(abs(e)>abs(a+b) for a,b,z,e in factors))
        one=storage["one"]
        volatility=dict(count=len(one),direction_flips=sum(min(x)<-EPS and max(x)>EPS for x in one),
            positive_all=sum(min(x)>EPS for x in one),negative_all=sum(max(x)<-EPS for x in one),
            tiny_all=sum(max(map(abs,x))<=EPS for x in one),
            median_abs_mean=stats.median(abs(stats.mean(x)) for x in one),
            median_within_sd=stats.median(stats.stdev(x) for x in one))
        output=dict(accuracy={m:classify(v) for m,v in storage["scores"].items()},
                    joint_forecast=classify(line),interaction=inter,volatility=volatility,guard_fallback=constant["fallback"],
                    full_selector_s=constant["selector_s"],posthoc_event_wins=[sum(x[j] for x in post) for j in (0,1)])
        for scope,rows,arms in [("frozen",windows,(*ARM,"random")),("closed",paths,CLOSED)]:
            if not rows:continue
            if scope=="closed":check(len(rows)==60,"closed coverage")
            pairs={}
            for a in NEW:
                for b in (("event","td","signed","rnd0","shuffled","first","mean","additive","joint","random")):
                    if a!=b and b in arms:pairs[a+"-"+b]=paired(rows,a,b)
            output[scope]=dict(n=len(rows),metrics=distribution(rows,arms),paired=pairs)
        if paths:
            output["operational"]={m:dict(average_picker_ms=stats.mean(additional[m]),
                speed_mae=stats.mean(x[0] for x in v),falls=sum(x[1] for x in v),limits=sum(x[2] for x in v),
                terminal_xy_m=stats.median(x[3] for x in v)) for m,v in signals.items()}
        out["axes"][axis]=output
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--write",action="store_true")
    p.add_argument("--frozen-only",action="store_true")
    a=p.parse_args()
    full=read_bundle(a.folder,"evaluation")
    result=summarize(full,None if a.frozen_only else read_bundle(a.folder,"closed"))
    if not a.frozen_only:
        dst=BASE/"summary.json"
        if a.write:save(dst,result)
        else:check(load(dst)==json.loads(json.dumps(result)),"summary mismatch")
    for k,x in result["axes"].items():print(k,x["interaction"],x["frozen"]["paired"]["joint-event"])
