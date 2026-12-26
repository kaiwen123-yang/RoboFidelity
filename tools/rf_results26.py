"""Read-only calculations from registered development receipts. Does not launch or retry any task."""
from pathlib import Path
import argparse
import json
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.rf_pool import check,read,sha,write
from tools.rf_ship26 import validate


def bootstrap(a,b,seed=261226):
    """One independent pair per parent, averaging optimization orders before resampling."""
    import numpy as np
    x,y=np.array(a,dtype=float),np.array(b,dtype=float)
    check(x.ndim==1 and x.shape==y.shape and len(x)>1,"paired samples")
    idx=np.random.default_rng(seed).integers(0,len(x),size=(20000,len(x)))
    d=x-y
    row=dict(n=len(x),mean=[float(x.mean()),float(y.mean())],delta=float(d.mean()),
             lower=int((d<0).sum()),higher=int((d>0).sum()),same=int((d==0).sum()),
             delta_interval=np.quantile(d[idx].mean(1),[.025,.975]).tolist())
    if y.min()>0 and x.min()>=0:
        row.update(ratio=float(x.mean()/y.mean()),
                   ratio_interval=np.quantile(x[idx].mean(1)/y[idx].mean(1),[.025,.975]).tolist())
    return row


def verify26(rows):
    controls,judge,warnings={},{},{}
    for b in (1,2):
        for w in (8,16,24):
            x=rows[f"e{b}-w{w}"]
            check(x["eligible"] and not x["first"] and x["matched"]==72,"judge")
            judge[x["id"]]=dict(wall=x["wall_s"],loop=sum(z["loop_s"] for z in x["costs"]),
                               cold=sum(z["cold_s"] for z in x["costs"]),matched=x["matched"])
        for c in (4,6,8,10,30):
            z=rows[f"print{b}-c{c}"]
            a,q=[z["modes"][k] for k in ("printed","quiet")]
            check((a["trace"]==q["trace"])==z["eligible"],"console result")
            warnings[z["id"]]=dict(exact=z["eligible"],first=z["first"],counts=[a["warnings"],q["warnings"]],
                loop=[a["loop_s"],q["loop_s"]],cold=[a["cold_s"],q["cold_s"]],phase=[a["timing"],q["timing"]])
    for robot in ("g1","panda"):
        for ms in (1,2):
            r=[rows[f"{robot}-{ms}-{seed}"] for seed in range(2317101,2317113)]
            modes=sorted({k.split("-")[0] for k in r[0]["results"]})
            for mode in modes:
                z={}
                for metric in ("success","unsafe"):
                    pairs=[]
                    for actor in ("trained","zero"):
                        pairs.append([sum(q["results"][f"{mode}-{s}-{actor}"][metric]
                                          for s in (2614201,2614202)) for q in r])
                    check(len(set(pairs[1]))==1,"zero control repeat")
                    z[metric]=dict(counts=pairs,total=[sum(a) for a in pairs],
                                   percentage_points=bootstrap(*[[n*100/96 for n in v] for v in pairs]))
                controls[f"{robot}-{ms}-{mode}"]=z
    return dict(controls=controls,judge=judge,warnings=warnings,
             notes="Controls are trained vs zero on the same 96 cases. CPU wall not credited. Judge uses both layout orders.")


def value26(rows):
    layers={}
    for age in (64,256,448):
        for code in (4,10):
            ids=[rows[f"test-{age}-{code}-{s}"] for s in range(2319025,2319041)]
            check(len({r["frozen"] for r in ids})==1,"fit identity")
            item={}
            for name in ("actor_sse","relative","kl","total_l2","adam_m","adam_v"):
                def get(r,m):
                    orders=r["results"][m]["orders"]
                    check(len(orders)==3,"shuffle count")
                    return [z[name] for z in orders]
                table={m:[get(r,m) for r in ids] for m in ids[0]["results"]}
                means={m:[statistics.mean(x) for x in v] for m,v in table.items()}
                versus={}
                for m in table:
                    if m=="signed":
                        continue
                    paired=bootstrap(means["signed"],means[m])
                    orders=[[x-y for x,y in zip(a,b,strict=True)] for a,b in zip(table["signed"],table[m],strict=True)]
                    paired.update(all_orders_lower=sum(max(x)<0 for x in orders),
                                  flips=sum(min(x)<0<max(x) for x in orders))
                    versus[m]=paired
                item[name]=dict(means={k:statistics.mean(v) for k,v in means.items()},signed_against=versus)
                if name=="actor_sse":
                    item[name]["per_parent_orders"]=table
            item["mean_selection_s"]={m:statistics.mean(r["results"][m]["physical"]["selection_s"] for r in ids)
                                      for m in ids[0]["results"]}
            item["mean_exchange_flips"]={m:statistics.mean(r["results"][m]["rms_or_flips"]["swap"] for r in ids)
                                         for m in ids[0]["results"]}
            item["shuffle_floor"]=statistics.mean(z["actor_sse"] for r in ids for z in r["shuffle_vs_reference"])
            layers[f"age{age}-low{code}"]=item
    return dict(layers=layers,scope="16 paired parents. Three orders averaged within parent. Lower SSE is better. Not formal quality.")


def platform26(rows):
    summary={}
    for robot in ("g1","panda"):
        for ms in (1,2):
            records=[rows[f"{robot}-ppo-{ms}-{s}"] for s in range(2651001,2651013)]
            check(all(r["updates"]==512 and r["decisions"]==512*16*32 for r in records),"work")
            for k in ("zero","initial_eval","64","256","448","512"):
                get=lambda r: r[k] if k in ("zero","initial_eval") else r["scores"][k]
                check(all([q["scenario"] for q in get(r)]==[2658101,2658102] for r in records),"panels")
                summary[f"{robot}-{ms}-{k}"]={name:[sum(q[name] for q in get(r)) for r in records]
                                          for name in ("success","unsafe")}
    support={k:[sum(x[m] for x in a["profiles"]) for m in ("success","unsafe")]
             for k,a in rows.items() if a["job"]["kind"]=="support"}
    hand={}
    for key,v in rows.items():
        if v["job"]["kind"]!="hold":
            continue
        cases=v["cases"]
        check(len(cases)==32,"hand cases")
        hand[key]={k:sum(z[k] for z in cases) for k in ("held","dropped","two_tip_end","coupled_frames","limit_frames")}
        hand[key].update(max_constraints=max(r["max_constraints"] for r in cases),
                         held_ids=[r["seed"] for r in cases if r["held"]])
    pairs={}
    for robot in ("g1","panda"):
        for metric in ("success","unsafe"):
            series=[summary[f"{robot}-{ms}-512"][metric] for ms in (1,2)]
            zero=summary[f"{robot}-1-zero"][metric]
            for k,(a,b) in zip(("ms2_vs_ms1","ms1_vs_zero","ms2_vs_zero"),
                               ((series[1],series[0]),(series[0],zero),(series[1],zero))):
                pairs[f"{robot}-{metric}-{k}"]=bootstrap([v/96*100 for v in a],[v/96*100 for v in b])
    return dict(support_success_unsafe=support,policies=summary,hand=hand,pairs_pp=pairs,
                scope="Native CPU 1 ms adjudication for G1 and Panda. Hand holding is a static diagnostic.")


def opportunity26(rows):
    scores={}
    for age in (256,448):
        branches=[rows[f"branches-{seed}-{age}"] for seed in range(2319041,2319049)]
        scores[str(age)]={m:[statistics.mean(z["actor_sse"] for z in r["table"][m]["metrics"]) for r in branches]
                          for m in branches[0]["table"]}
    screen={}
    for seed in range(2319041,2319049):
        q=[rows[f"screen-{seed}-{i}"]["scores"] for i in range(3)]
        screen[seed]={k:[[z[k]["strict"],z[k]["fall"],z[k]["joint_limit"]] for z in q] for k in q[0]}
    return dict(actor_sse=scores,screen=screen,scope="Eight paired parents, CPU diagnostics only. No formal pass.")


def dex26(rows):
    data={}
    paired={}
    for task in ("hold","spin","reorient"):
        data[task]={"controls":{arm:{k:z[k] for k in ("n","success","held","drop","limit","goals","support_yaw_mean")}
                    for arm,z in rows["zero-"+task]["controls"].items()}}
        for dt in (2,5):
            cohort=[rows[f"{task}-{s}-{dt}"] for s in range(2681001,2681009)]
            check(all(r["adam"]==8192 and r["steps"]==32*32*512 for r in cohort),"hand training budget")
            group={}
            for step in (0,128,256,384,448,512):
                series=[r["saved"][str(step)]["score"] if step else r["initial_score"] for r in cohort]
                for row in series:
                    v=row["per_case"]
                    check(row["n"]==32 and row["scenario"]==2687801 and row["judge_ms"]==1.,"panel")
                    check(sum(v["qualified"])==row["success"] and sum(v["drop"])==row["drop"],"qualification")
                    for i in range(32):
                        ok=not v["drop"][i] and v["hold"][i]>=10 and not v["limited"][i]
                        if task=="spin":
                            ok=ok and v["support_yaw"][i]>=3.141592653589793 and v["tip_changes"][i]>=2
                        elif task=="reorient":
                            ok=ok and v["goals"][i]>=1
                        check(ok==v["qualified"][i],"per-case verdict")
                group[str(step)]=dict(**{k:[r[k] for r in series] for k in
                    ("success","held","drop","limit","goals","double_goal","support_yaw_mean","axis_error_sum_mean")},
                    turn_max=max(v for r in series for v in r["per_case"]["support_yaw"]),
                    best_angle_mean=[statistics.mean(z for z in r["per_case"]["best_angle"]) for r in series])
            group["clocks"]=[r["clocks"] for r in cohort]
            group["cold_s"]=[r["seconds"] for r in cohort]
            data[task][str(dt)]=group
        a,b=data[task]["2"],data[task]["5"]
        check(a["0"]==b["0"],"paired initial judges")
        paired[task]={k:bootstrap(b["512"][k],a["512"][k]) for k in
                      ("success","drop","support_yaw_mean","best_angle_mean")}
    return dict(arms=data,paired_5_minus_2=paired,scope="Eight native PPO seeds per task with matched initial networks and 32 shared cases.")


def engine26(rows):
    from tools.rf_graph26 import mismatch
    cost={}
    migration={}
    timing={}
    probes={}
    for k,r in rows.items():
        kind=r["job"]["kind"]
        if kind=="hybrid":
            methods=r["rows"]["late"]["methods"]
            for name,x in r["rows"].items():
                for m,v in x["methods"].items():
                    check(len(v["ms"])==12 and statistics.median(v["ms"])==v["median_ms"],"timing")
                    check(v["eligible"] and v["hashes"]==x["reference"] and v["first"] is None,"action")
            cost[k]={n:v["median_ms"] for n,v in methods.items()}
        if kind=="migration":
            d=mismatch(r["reference"][2:],r["moved"])
            check(d==r["comparison"] and not d["first"],"migration")
            migration[k]=dict(comparison=d,transfers=r["transfers"])
        if kind=="compare":
            a,b=sorted((rows[z] for z in r["job"]["needs"]),key=lambda x:x["job"]["method"])
            d=mismatch(a["trace"],b["trace"])
            check(d==r["comparison"] and not d["first"],"training identity")
            timing[k]=dict(comparison=d,wall_s=r["wall_s"],learn_ratio=r["learn_ratio"],
                           wall_ratio=r["wall_ratio"],work=r["work"],warning_actions=r["warning_actions"])
        if kind=="adjoint":
            probes[k]=r["rows"]
    check((len(cost),len(migration),len(timing),len(probes))==(36,8,8,4),"original scope")
    return dict(hybrid_late_ms=cost,migration=migration,training=timing,adjoint=probes,
                scope="Four original 16-wide setup failures remain. See bridge26 for separate replacements.")


def bridge26(rows):
    from tools.rf_graph26 import mismatch
    restored={}
    guards={}
    measurements={}
    identity={}
    for k,r in rows.items():
        kind=r["job"]["kind"]
        if kind=="repair":
            restored[k]=r["rows"]
        if kind=="guard":
            guards[k]=dict(eligible=r["eligible"],fallback=r["fallback"],contacts=r["contacts"],shin=r["shin"])
        if kind not in ("closed","identity"):
            continue
        cost=[row.get("cost") for row in r["trace"] if "cost" in row]
        info=dict(inside_s=r["inside_s"],measurement_s=r["measured_s"],work=r["decisions"],
                  setup_s=r["init_s"],warnings=r["warnings"])
        if cost:
            info["routing"]={m:sum(z[m] for z in cost) for m in
                ("high","general","general_actions","attempts","replayed","warnings")}
            info["reasons"]={key:sum(z["reasons"][key] for z in cost) for key in cost[0]["reasons"]}
        measurements[k]=info
        if kind=="identity":
            ref=rows[r["job"]["needs"][0]]
            small=[dict(identities={str(s):v["identities"][str(s)] for s in r["job"]["seeds"]})
                   for v in ref["trace"]]
            check(mismatch(small,r["trace"])==r["comparison"],"identity")
            identity[k]=r["comparison"]
    return dict(repaired=restored,guards=guards,measurements=measurements,identity=identity,
                scope="Per-action closed-loop training measurements with fallback, no E12 or B3 credit.")


def pulse26(rows):
    table={}
    for age in (256,448):
        cohort=[rows[f"holdout-{age}-{s}"] for s in range(2319009,2319021)]
        for code in (4,10):
            q=[r["table"][str(code)] for r in cohort]
            events=sum(int(r["summary"][str(code)]["events"][0]) for r in cohort)
            result=dict(events=events,methods={})
            def values(k):
                return [[y["actor_sse"] for y in v["methods"][k]["orders"]] for v in q]
            for k in ("random","event","gap","td","actor"):
                unrolled=values(k)
                e=[statistics.mean(x) for x in unrolled]
                result["methods"][k]=dict(sse=unrolled,
                     relative_to_random=bootstrap(e,[statistics.mean(x) for x in values("random")]),
                     relative_to_event=bootstrap(e,[statistics.mean(x) for x in values("event")]),
                     local_energy=[statistics.mean(v["capture"][k]["energy"][j] for v in q) for j in (0,1)],
                     covered=sum(v["capture"][k]["flips"] for v in q),
                     rollout_flips=sum(v["methods"][k]["swap_flips"] for v in q),
                     mean_selector_s=statistics.mean(v["methods"][k]["selection_s"] for v in q))
            table[f"{age}-{code}"]=result
    return dict(table=table,scope="Paired local single-step labels and real on-policy requests are separate.")


def fleet26(rows):
    result={}
    for b in (1,2):
        comp=rows[f"compare-{b}"]
        table=comp["result"]
        for name,x in table.items():
            src=rows[f"f{b}-{name}"]
            check(len(src["trace"])==24 and x["work"]==3604480,"service workload")
            z=list(src["trace"].values())
            x.update(wait_s=statistics.mean(v["wait_s"] for v in z),
                     wait_max_s=max(v["wait_s"] for v in z),
                     per_robot={robot:max(v["end_s"] for v in z if v["robot"]==robot) for robot in ("g1","panda")},
                     device_warnings=src["warnings"],setup=src["init_s"])
        result[str(b)]=table
    return dict(layouts=result,scope="Cold in-worker measured wall through final saving. Native CPU verification overlaps later groups.")


def mechanism26(rows):
    from tools.rf_mechanism26 import shapley, GROUPS
    import math
    strata={}
    for age in (256,448):
        for code in (4,10):
            cohort=[rows[f"m-{age}-{s}-{code}"] for s in range(2319009,2319021)]
            for q in cohort:
                check(q["groups"]==list(map(list,GROUPS)) and q["job"]["dt"]==code/10,"intervention")
                a,b=q["table"]["necessary"]["info"],q["table"]["matched"]["info"]
                check(a["k"]==b["k"] and a["substeps"]==b["substeps"] and len(a["k"])==32,"quota")
            arms={}
            for name in ("event","random","necessary","matched"):
                z=[r["table"][name] for r in cohort]
                for x in z:
                    check(len(x["orders"])==3 and len(x["exchange_flips"])==32,"coverage")
                    check(next((i for i,v in enumerate(x["exchange_flips"],1) if v),None)==x["first_change"],"first")
                err=[statistics.mean(v["sse"] for v in r["orders"]) for r in z]
                credit=[statistics.mean(v["only_event_reward"] for v in r["orders"]) for r in z]
                arms[name]=dict(sse=err,reward_only_vs_original=bootstrap(credit,err),
                                first=[r["first_change"] for r in z],
                                exchange_flips=sum(sum(r["exchange_flips"]) for r in z),
                                term_changed=sum(r["term_changed"] for r in z),
                                worlds=sum(sum(r["info"].get("k",[128]*32)) for r in z)/(32*len(z)),
                                substeps=sum(r["info"]["substeps"] for r in z),
                                newton=sum(r["info"]["newton"] for r in z))
                if name in ("necessary","event"):
                    per_order=[v for r in z for v in r["orders"]]
                    for v in per_order:
                        d={int(k):x for k,x in v["factorial"].items()}
                        check(d[7]==0 and d[0]==v["sse"] and shapley(d)==v["shares"],"Shapley recovery")
                    frac=[sum(v["shares"][i] for v in per_order)/sum(v["sse"] for v in per_order) for i in range(3)]
                    check(math.isclose(sum(frac),1.,abs_tol=1e-8),"balance")
                    arms[name].update(fractions=frac,
                        only_advantage_value=[statistics.mean(v["factorial"]["2"] for v in r["orders"]) for r in z])
            for first,other in (("event","random"),("necessary","matched")):
                arms[first]["vs_random"]=bootstrap(arms[first]["sse"],arms[other]["sse"])
            strata[f"{age}-{code}"]=arms
    return dict(table=strata,groups=GROUPS,
                scope="Post-hoc replacements. Fractions are sums of contributions divided by total SSE. Paired by parent.")


def summary(path,kind):
    end=validate(path)
    rows={k:read(path/"receipts"/(k+".json")) for k,v in end["states"].items() if v in ("done","negative")}
    failures={k:s for k,s in end["states"].items() if s not in ("done","negative")}
    if kind=="engine26":
        check(failures=={f"a{b}-{k}-16":"failed" for b in (1,2) for k in (2,10)},"unexpected failures")
    else:
        check(not failures,"incomplete run")
    if kind not in ("bridge26","fleet26"):
        check(all(r["eligible"] for r in rows.values()),"inspect negative evidence")
    result=globals()[kind](rows)
    return dict(batch=kind,plan=end["plan"],completed=end["at"],n=len(rows),**({"failures":failures} if failures else {}),
                source=read(path/"registration.json")["source"],release=read(path/"upload/verified.json"),
                resampling="20,000 paired draws of parents with replacement, default_rng(261226), percentile 95%, exploratory.",
                **result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("kind",choices=["verify26","value26","platform26","opportunity26","dex26","engine26","bridge26","pulse26","fleet26","mechanism26"])
    p.add_argument("out",type=Path)
    a=p.parse_args()
    obj=summary(a.root,a.kind)
    if a.out.exists():
        check(read(a.out)==json.loads(json.dumps(obj)),"result changed")
    else:
        write(a.out,obj)
    print(sha(a.out))
