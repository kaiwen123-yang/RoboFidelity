"""Recheck nested thresholds and compare abstention to the same starting allocation."""
import argparse
import json
import statistics as ss
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from tools.rf_quality_report import BASE,STARTS,TEST,AXES,key,counts,sha,check,digest,save,load,equal,bundle

LEVELS=("any","locked","quarter","half","one")


def aggregate(folder):
    rows={a:[] for a in AXES}
    with bundle(folder,"abstain") as z,bundle(folder,"measures") as earlier:
        for p in (2,3):
            idx=json.loads(z.read(f"abstain/index-{p}.json"))
            check(len(idx["records"])==12 and idx["source"]==digest(ROOT/"tools/rf_quality_abstain.py"),"source")
            for s in TEST:
                for u in (128,320,448):
                    k=key(s,u,p)
                    data=z.read("abstain/"+k+".json")
                    sample=json.loads(data)
                    src=earlier.read("rank/"+k+".json")
                    check(sha(data)==idx["records"][k] and sha(src)==sample["parent"],"data binding")
                    baseline=json.loads(src)
                    for row,orig in zip(sample["blocks"],baseline["results"],strict=True):
                        m=row["masks"]
                        actual=orig["metrics"]["guard"]
                        check(row["axis"]==orig["axis"] and row["start"]==orig["start"] and
                              m["locked"]==actual["mask"] and row["costs"]["locked"]==
                              [v[:2] for v in actual["orders"]],"primary truth")
                        check(all(counts(v)==[4]*32 for v in m.values()),"same seats")
                        decisions={a:int(v,16)^int(m["stay"],16) for a,v in m.items()}
                        for a,b in zip(LEVELS,LEVELS[1:]):
                            check(decisions[a]&decisions[b]==decisions[b],"non-nested masks")
                        for j in range(32):
                            counts_at_tick={name:((v>>(16*j))&65535).bit_count() for name,v in decisions.items()}
                            check(set(counts_at_tick.values())<={0,2} and
                                  counts_at_tick["locked"]==counts_at_tick["placebo"],"placebo")
                        cost={name:ss.mean(z[0] for z in values) for name,values in row["costs"].items()}
                        changes={a:v.bit_count()//2 for a,v in decisions.items()}
                        rows[row["axis"]].append((s,cost,changes))
    result={}
    for axis,obs in rows.items():
        check(len(obs)==120,"balanced windows")
        summary={}
        for a in ("stay","placebo",*LEVELS):
            d=[cost[a]-cost["stay"] for s,cost,q in obs]
            summary[a]=dict(mean_d=ss.mean(cost[a] for s,cost,q in obs),changed=sum(q[a] for s,cost,q in obs),
                wins=sum(v<0 for v in d),losses=sum(v>0 for v in d),ties=d.count(0),
                by_seed={str(s):ss.mean(v for v,(i,_,_) in zip(d,obs) if i==s) for s in TEST})
        result[axis]=summary
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--write",action="store_true")
    a=p.parse_args()
    values=aggregate(a.folder)
    path=BASE/"confidence.json"
    if a.write:save(path,values)
    else:check(equal(values,load(path)),"confidence summary")
    for axis,methods in values.items():
        for m,x in methods.items():print(axis,m,x["changed"],round(x["mean_d"]*100,4),x["wins"],x["losses"])
