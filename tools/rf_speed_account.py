"""Account for delivered work on the same card; neither a GPU-occupancy proxy nor a rescue score."""
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import argparse
import json
import statistics as ss
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.rf_world_state import digest,check,load,save

LIVE=(("behave18","c03-N_guard",941017),("balance20","b01-N_q50",952001))
WINDOWS={"before":("14:26:00","14:43:30"),"solver_test":("14:52:15","14:56:45"),
         "gap":("15:05:55","15:15:50"),"short_ppo":("15:17:35","15:22:40")}


def timing(root):
    rows=[]
    for base,wave,seed in LIVE:
        folder=root/base/"run"/wave
        with (folder/"blocks.jsonl").open("rb") as f:
            b=[json.loads(next(f)) for _ in range(310)]
        with (folder/str(seed)/"progress.jsonl").open("rb") as f:
            p=[json.loads(next(f)) for _ in range(310)]
        check(all(x["update"]==y["update"]==i+1 and x["physical_steps"]==(i+1)*1638400 and
                 y["policy_decisions"]==(i+1)*16384 and x["quota"]==128 for i,(x,y) in enumerate(zip(b,p))),"clock")
        for j in range(1,len(b)):
            rows.append(dict(wave=wave,update=j+1,start=p[j-1]["at"],end=p[j]["at"],
                seconds=b[j]["from_loop_s"]-b[j-1]["from_loop_s"]))
    result={}
    for label,(start,stop) in WINDOWS.items():
        part=[r for r in rows if r["start"]>="2026-12-20T"+start and r["end"]<"2026-12-20T"+stop]
        rates={}
        for _,wave,_ in LIVE:
            group=[r for r in part if r["wave"]==wave]
            check(len(group)>5,"not enough matched updates")
            secs=[r["seconds"] for r in group]
            rates[wave]=dict(n=len(group),first=group[0]["update"],last=group[-1]["update"],
                        mean_s=ss.mean(secs),median_s=ss.median(secs),actions_s=131072/ss.mean(secs))
        result[label]=dict(begin=start,end=stop,queues=rates,combined_actions_s=sum(r["actions_s"] for r in rates.values()),
                           included=part)
    return result


def screen(root):
    base=root/"behave18"
    byarm=defaultdict(list)
    for f in sorted((base/"analysis").glob("c0[12]-*.json")):
        a=load(f)
        rec=load(base/"records"/f.name)
        rev=load(base/"review"/f.name)
        check(a["train"]==digest(base/"records"/f.name) and rec["clock"]["rc"]==0 and
              len(a["scores"])==8 and abs(sum(v["seconds"] for v in a["scores"].values())-a["eval_s"])<1.e-6,"evidence")
        check(abs(a["training_s"]+a["eval_s"]-rev["cost_s"])<1.e-5,"cost clock")
        byarm[a["arm"]].append(dict(wave=a["wave"],bound=digest(f),train=a["training_s"],
              evaluation=a["eval_s"],actions=rec["total_decisions"],substeps=8*rec["physics"]*512,
              success=a["pass_rate"],fall=a["fall_rate"],confirmed=rev["confirmed"],final=a["final_hits"]))
    check(len(byarm)==13 and all(len(v)==2 for v in byarm.values()),"screening completeness")
    table={}
    for k,pair in byarm.items():
        total=sum(r["train"]+r["evaluation"] for r in pair)
        n=sum(r["confirmed"] for r in pair)
        table[k]=dict(hours=total/3600,eval_share=sum(r["evaluation"] for r in pair)/total,
           policies_per_hour=16*3600/total,confirmed=n,confirmed_per_hour=n*3600/total,
           final_per_hour=sum(r["final"] for r in pair)*3600/total,rows=pair)
    return table


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    a=cli.parse_args()
    out=dict(source=digest(__file__),screen=screen(a.root),interference=timing(a.root),
             caveat="completed windows and screening-wave work; nonrandom windows, no causal comparison")
    save(a.root/"speed20/results/account.json",out)
    print({k:round(v["combined_actions_s"]) for k,v in out["interference"].items()})
    print({k:round(v["confirmed_per_hour"],2) for k,v in out["screen"].items()})
