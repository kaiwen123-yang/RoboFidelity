"""Check policy identity and launch padding against the actual per-update request and replay traces from both timing orders."""
from pathlib import Path
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_review27 as review
from tools.rf_pool import check,sha
from tools.rf_relay26 import summarize_costs

ARMS=("exchange","noC","noA")
FIELDS=("adam","feedback","flags","history","metrics","net","physics","request","rng","rollout","task")


def counts(records):
    m=summarize_costs(records)
    active=m["general"]
    done=0
    load=0
    units=0
    for x in records:
        for tag,t in x["tier"].items():
            all_slots=t["launches"]*t["capacity"]
            check(all_slots>=t["requested"],"capacity")
            units+=all_slots
            load+=all_slots*int(tag)*10
            done+=t["requested"]*int(tag)*10
    check(active==sum(z["requested"] for z in m["tier"].values()),"world-actions")
    check(done==m["replayed"],"requested microsteps")
    return dict(physical_ticks=32*len(records),requested=active,requested_steps=done,
                launched_slots=units,padded_steps=load,utilization=active/units,
                filled_work_fraction=done/load,launches=sum(z["launches"] for z in m["tier"].values()),
                both=m["both"],selector_ms=m["selector_ms"],cap=m["reasons"]["4"])


def comparison(a,b):
    check(a.keys()==b.keys()==set(map(str,range(2319025,2319049))),"IDs")
    hits={f:[0]*64 for f in FIELDS}
    first={}
    for s in sorted(a):
        check(len(a[s])==len(b[s])==64,"trajectory length")
        for i,(x,y) in enumerate(zip(a[s],b[s],strict=True)):
            check(x.keys()==y.keys()==set(FIELDS),"trajectory fields")
            for k in FIELDS:
                if x[k]==y[k]:
                    hits[k][i]+=1
                else:
                    first.setdefault(k,[s,i+1])
    return {k:dict(matching_updates=sum(v),exact_by_iteration=v,first_different=first.get(k))
            for k,v in hits.items()}


def run(base):
    b=review.Batch(base,"resume27")
    out={}
    for seq in (1,2):
        trajectories={}
        accounting={}
        for arm in ARMS:
            key=f"d{seq}-{arm}"
            r=b.receipt(key)
            f=f"runs/{key}/trace.json"
            z=b.item(f)
            check(b.files[f]["sha256"]==r["trace"] and summarize_costs(z["costs"])==r["costs"],
                  "trace binding")
            check(r["decisions"]==25165824 and r["costs"]["high"]==6291456,"work")
            trajectories[arm]=z["trajectory"]
            accounting[arm]=counts(z["costs"])
        out[seq]=dict(counts=accounting,
                      vs_fixed=comparison(trajectories["exchange"],trajectories["noC"]),
                      vs_general=comparison(trajectories["exchange"],trajectories["noA"]))
    return dict(info=b.info(),orders=out,source_sha256=sha(ROOT/"data/review27/joint64-results.json"),
                scope="Hashes cover whole requests per identity per update. Different lists can still overlap. Capacity counts are not elapsed time.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    result=run(args.base)
    with args.output.open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(",",":"))
        f.write("\n")
    for seq,z in result["orders"].items():
        print(seq,z["counts"],[(k,v["matching_updates"]) for k,v in z["vs_general"].items()])
