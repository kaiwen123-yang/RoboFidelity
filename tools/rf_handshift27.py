"""Compare each of the same 768 hand test cases at 5 and 2 ms training. Use only one execution per seed."""
from pathlib import Path
import argparse
import json
import math
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.rf_pool import check,sha,read
from tools.rf_reconcile26 import signature
from tools import rf_review27 as raw, rf_handshare26 as hand, rf_pairvideo27 as video

REASONS=("drop","limit","angle","contact_change","finish","pass")


def failure(c):
    k=next((j for j,cond in enumerate((c["drop"],c["limited"],c["support_yaw"]<math.pi,
           c["tip_changes"]<2,c["hold"]<10)) if cond),5)
    check(c["qualified"]==(k==5),"case label")
    return k


def score(batch,ms):
    table={}
    for block in (1,2):
        key=f"train-{block}-shared"
        r=batch.receipt(key)
        check(r["job"]["ms"]==ms and r["job"]["seeds"]==list(range(hand.FULL[block-1],hand.FULL[block-1]+6)),
              "shared cohort")
        for seed,obs in r["observations"].items():
            for u in hand.POINTS:
                path=f"runs/{key}/{r['locations'][seed]}/{seed}/evaluation-{u}.json"
                panels=batch.item(path)
                z=r["evaluation"][seed][str(u)]
                check(sha(batch.top/path)==z["sha256"] and signature(panels)==z["signature"]
                      and hand.qualified(panels)==z["qualified"],"scoring")
                cases={}
                for i,panel in enumerate(panels,1):
                    hand.validate_panel(panel)
                    for j in range(32):
                        cases[i,j]={k:v[j] for k,v in panel["per_case"].items()}
                check(len(cases)==64 and sum(x["qualified"] for x in cases.values())==z["success"],
                      "native coverage")
                table[block,int(seed),u]=dict(initial=obs["initial"],cases=cases,grade=z["qualified"],
                                             success=z["success"],drop=z["drops"],limit=z["limit"])
    check(len(table)==60,"12 x five checkpoints")
    return table


def compare(left,right,u):
    check(left.keys()==right.keys(),"identities")
    grid=[[0]*6 for _ in range(6)]
    transitions={}
    paired={}
    videos={}
    for b,s,t in sorted(left):
        if t!=u:
            continue
        a,c=left[b,s,t],right[b,s,t]
        check(a["initial"]==c["initial"] and a["cases"].keys()==c["cases"].keys(),"matched host")
        hits=[0]*4
        for k,x in a["cases"].items():
            y=c["cases"][k]
            q,w=failure(x),failure(y)
            grid[q][w]+=1
            hits[0 if q==w==5 else 1 if q==5 else 2 if w==5 else 3]+=1
            if u==512 and any((s,*k)==(r[1],r[2]+1,r[3]) for r in video.CASES):
                videos[s]=dict(scenario=hand.PANELS[k[0]-1],index=k[1],pair=[x,y])
        transitions[s]=hits
        paired[s]=[[z[k] for k in ("success","drop","limit","grade")] for z in (a,c)]
    check(sum(map(sum,grid))==768 and len(paired)==12,"fixed case count")
    def paired_stat(i,denominator):
        def values(ms):
            return [[100*paired[s][ms][i]/denominator for s in range(first,first+6)] for first in hand.FULL]
        return raw.summary(values(0),values(1))
    return dict(pairs=paired,transitions=transitions,matrix=grid,totals=[sum(v) for v in zip(*transitions.values())],
                success_pp=paired_stat(0,64),drop_pp=paired_stat(1,64),limit_pp=paired_stat(2,64),
                snapshot_pp=paired_stat(3,1),examples=videos)


def run(base):
    a,b=(raw.Batch(base,k) for k in ("handshare26","palm27"))
    check(a.h==video.PLAN and b.h==video.SECOND,"frozen input")
    left,right=score(a,5),score(b,2)
    rows={u:compare(left,right,u) for u in hand.POINTS}
    check(len(rows[512]["examples"])==3,"replay coverage")
    prior=read(ROOT/"data/review27/video.json")["pairs"]
    check(all(rows[512]["examples"][v["seed"]]["pair"][0]==v["pair"][1]["case"] for v in prior),
          "changed earlier video case")
    return dict(order_ms=[5,2],channels=REASONS,counts=["both_pass","lost","gained","both_fail"],
                paired_fields=["success","drop","limit","snapshot"],times=rows,
                inputs=[a.info(),b.info()],scope="Paired training clocks, shared 6. Different physics. No throughput ratio.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("new",type=Path)
    args=p.parse_args()
    x=run(args.root)
    with args.new.open("x",encoding="utf8",newline="\n") as f:
        json.dump(x,f,sort_keys=True,separators=(",",":"),allow_nan=False)
        f.write("\n")
    print({k:r["totals"] for k,r in x["times"].items()})
