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


def summary(path,kind):
    end=validate(path)
    rows={k:read(path/"receipts"/(k+".json")) for k,v in end["states"].items() if v in ("done","negative")}
    check(len(rows)==len(end["states"]),"incomplete run")
    check(all(r["eligible"] for r in rows.values()),"inspect negative evidence")
    result=globals()[kind](rows)
    return dict(batch=kind,plan=end["plan"],completed=end["at"],n=len(rows),
                source=read(path/"registration.json")["source"],release=read(path/"upload/verified.json"),
                resampling="20,000 paired draws of parents with replacement, default_rng(261226), percentile 95%, exploratory.",
                **result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("kind",choices=["verify26","value26","platform26","opportunity26"])
    p.add_argument("out",type=Path)
    a=p.parse_args()
    obj=summary(a.root,a.kind)
    if a.out.exists():
        check(read(a.out)==json.loads(json.dumps(obj)),"result changed")
    else:
        write(a.out,obj)
    print(sha(a.out))
