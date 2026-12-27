"""Pair original E12 scenes and calculate the measured time left for equal-quality delivery."""
from collections import Counter
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from robofidelity import prefix27 as scope
from tools import rf_review27 as review
from tools.rf_pool import check, read, sha

CAUSES = ("terminal","before","dense_settled","speed","progress","position_ok","switch","success")
CLOCK = ("pre","stopped","restart50","restart75","later")
ARMS = ("graph-1-2","graph-1-4","graph-2-2","graph-2-4")


def stage(world, t):
    a,b = scope.interval(world)
    check(a is not None and 0<=t<600,"stop clock")
    return CLOCK[sum(t>=x for x in (a,b,b+50,b+75))]


def breakdown(r):
    """First excluded criterion. Never interpret uncomputed criteria on terminated trajectories."""
    masks = {k:int.from_bytes(bytes.fromhex(v),"little") for k,v in r["mask"].items()}
    check(all(len(v)==80 for v in r["mask"].values()) and
          all(v.bit_count()==r["counts"][k] for k,v in masks.items()), "mask")
    check(len(r["first"])==len(r["reason"])==384 and len(r["exchange"])==320,"case vector")
    check(all(0<=t<=600 and (t==600)==(why==0) for t,why in zip(r["first"],r["reason"])),"termination")
    out = []
    for i in range(320):
        t = r["first"][64+i]
        check((t==600)==bool((masks["full"]>>i)&1), "full mask")
        if t<600:
            why = 0
        else:
            checks = [bool((masks[g]>>i)&1) for g in CAUSES[1:6]]+[r["exchange"][i]>0]
            why = next((j+1 for j,passed in enumerate(checks) if not passed),7)
        check((why==7)==bool((masks["exchange_joint"]>>i)&1),"strict mask")
        out.append(why)
    check(out.count(7)==r["strict"],"strict count")
    return out


def identical_until(left, right, world, cut):
    """Failure at cut itself belongs to the post-fork trajectory."""
    def visible(x):
        t = x["first"][world]
        return (t, x["reason"][world]) if t<cut else None
    return visible(left)==visible(right)


def audit_prefix(group):
    check(set(group)==set(scope.PANELS),"panels")
    check(len({(r["seed"],r["update"],r["actor"],r["checkpoint"]) for r in group.values()})==1,
          "different input actors")
    now, lag, straight = (group[k] for k in scope.PANELS)
    counts = Counter(queries=0,mismatches=0,pre_fork_failures=0)
    first = None
    for w in range(scope.N):
        x,y = scope.fork(w,"exact")
        for i,(a,b,t) in enumerate(((now,lag,x),(lag,straight,y))):
            counts["queries"]+=1
            counts["pre_fork_failures"]+=int(a["first"][w]<t)
            if not identical_until(a,b,w,t):
                counts["mismatches"]+=1
                if first is None:
                    first = [a["seed"],a["update"],w,i,t,a["first"][w],b["first"][w]]
    return counts,first


def matched(fine, coarse):
    """Use the same training ID, panel and scenario. Frame or case counts are not independent draws."""
    check(fine.keys()==coarse.keys() and len(fine)==48*3,"pair coverage")
    matrix = [[0]*8 for _ in range(8)]
    groups = {g:Counter() for g in scope.GROUPS[1:]}
    timed = {k:Counter() for k in ("fine","coarse","lost","gained")}
    by_seed = {}
    for key in sorted(fine):
        a,b = fine[key],coarse[key]
        check((a["seed"],a["panel"])==key==(b["seed"],b["panel"]) and a["update"]==b["update"],"roster")
        losses = by_seed.setdefault(str(key[0]),[0,0,0,0])
        for w,(p,q) in enumerate(zip(breakdown(a),breakdown(b)),64):
            matrix[p][q]+=1
            which = "both" if p==q==7 else "lost" if p==7 else "gained" if q==7 else "neither"
            losses[("both","lost","gained","neither").index(which)]+=1
            groups[scope.GROUPS[w//64]][which]+=1
            for k,z,r,partner,label in (("fine",p,a,q,"gained"),("coarse",q,b,p,"lost")):
                if z==0:
                    clock = stage(w,r["first"][w])
                    timed[k][clock]+=1
                    if partner==7:
                        timed[label][clock]+=1
    lost = matrix[7][:7]
    gained = [row[7] for row in matrix[:7]]
    check(sum(map(sum,matrix))==48*960 and sum(lost)==sum(v[1] for v in by_seed.values()) and
          sum(gained)==sum(v[2] for v in by_seed.values()) and all(sum(v)==960 for v in by_seed.values()),
          "paired totals")
    return dict(matrix=matrix,lost=lost,gained=gained,delta=sum(gained)-sum(lost),
                by_seed=by_seed,groups=groups,termination=timed)


def envelope(seconds,rollout,judge_loop,judge,train):
    """Amdahl-style counterfactuals for this observed path, with the same delivery point and work."""
    check(0<rollout<=train<=seconds and 0<judge_loop<=judge and train+judge<=seconds+.001, "disjoint time")
    floor = seconds-rollout
    return dict(t=seconds,rollout=rollout,train_other=train-rollout,exam_loop=judge_loop,exam_other=judge-judge_loop,
                idle=seconds-judge-train,training_only_ceiling=seconds/(seconds-train),
                rollout_only_ceiling=seconds/floor,rollout_fraction_needed_for_15pct=.15*seconds/rollout,
                t0_required_for_10x_at_current_t=10*seconds,
                lower_t0_required_at_zero_rollout=10*floor)


def run(base):
    batch = review.Batch(base,"long26")
    graph = read(ROOT/"data/review27/overnight.json")["long"]["arms"]
    costs, evidence, transitions = {}, Counter(), {}
    mismatch = None
    for step in review.STEPS:
        raw = {2:{},4:{}}
        for arm in ARMS:
            key = arm+"-u"+str(step)
            r = batch.receipt(key)
            ref, = r["recorded"]
            rows = review.raw_panel(batch,key,"group0-rows.json",ref["raw"],r["rows"])
            per = {}
            for row in rows:
                check(row["update"]==step, "age")
                k = row["seed"],row["panel"]
                group = raw[int(arm[-1])]
                check(k not in group,"duplicate panel")
                group[k] = row
                per.setdefault(k[0],{})[k[1]]=row
            check(len(per)==24, "policy coverage")
            for triple in per.values():
                z,f = audit_prefix(triple)
                evidence.update(z)
                if f and mismatch is None:
                    mismatch = [arm,*f]
        results = matched(raw[2],raw[4])
        if step!=512:
            del results["by_seed"]
        transitions[step]=results
    for arm in ARMS:
        source=graph[arm]
        record=batch.receipt(arm+"-report")
        check(record["train_s"]==source["train_s"] and record["wall_s"]==source["complete_s"]
              and record["deliveries"]==sorted(t for u,t in source["confirmations"].values()),"clock")
        n=len(record["deliveries"])
        row=dict(confirmed=n,t6=None,t7=source["t7"],first=record["deliveries"][0] if n else None)
        if n>=6:
            sec = record["deliveries"][5]
            until = [batch.receipt(arm+"-u"+str(u)) for u in review.STEPS]
            until = [r for r in until if max(r["clock"].values())<=sec]
            row.update(t6=sec,blocks_to_six=len(until),
                       **envelope(sec,source["components"]["rollout"],
                                  sum(x["recorded"][0]["loop_s"] for x in until),
                                  sum(x["judge_s"] for x in until),source["train_s"]))
        costs[arm] = row
    check(evidence["queries"]==4*8*24*384*2, "prefix query count")
    return dict(source=batch.info(),clock=costs,first_difference=mismatch,checks=evidence,
                order=CAUSES,termination_order=CLOCK,by_seed_columns=["both","lost","gained","neither"],
                pairing=transitions,input=sha(ROOT/"data/review27/overnight.json"),
                scenarios={k:scope.budget(k) for k in (*scope.MODES,"exact")},
                scope="48 development IDs. Fixed evaluation point and other costs in the model. Not a B0/B3 observation.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    result=run(args.base)
    with args.output.open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(",",":"))
        f.write("\n")
    print(result["checks"],result["first_difference"])
