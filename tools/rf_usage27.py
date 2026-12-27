"""Report sampled device activity separately from reserved time during completed experiments."""
from datetime import datetime
from pathlib import Path
from collections import defaultdict
import csv
import json
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_review27 as review
from tools.rf_pool import check,sha


def report(spans,samples):
    check(spans,"missing intervals")
    ordered=sorted(spans)
    check(all(a[1]<=b[0] for a,b in zip(ordered,ordered[1:])),"overlapping device jobs")
    elapsed=ordered[-1][1]-ordered[0][0]
    total=sum(b-a for a,b,*_ in spans)
    rows=defaultdict(list)
    for start,end,name,key in spans:
        check(end>start,"nonpositive interval")
        for sec,pct,memory in samples:
            if start+1<=sec<end-1:
                rows[name].append((pct,memory))
    out={}
    for stage,z in rows.items():
        utilization,memory=zip(*z)
        out[stage]=dict(samples=len(z),gpu_median=statistics.median(utilization),
                        gpu_mean=statistics.mean(utilization),min_gpu=min(utilization),max_gpu=max(utilization),
                        memory_median_mib=statistics.median(memory),memory_max_mib=max(memory))
    return dict(samples=out,occupied_s=total,span_s=elapsed,gaps_s=elapsed-total,
                job_count=len(spans),by_stage_s={k:sum(b-a for a,b,n,key in spans if n==k)
                    for k in sorted({q[2] for q in spans})})


def run(base,name):
    b=review.Batch(base,name)
    check(set(b.states.values())<={"done","negative","skipped","blocked"},"incomplete or failed")
    spans=[]
    for t in b.plan["tasks"]:
        k=t["id"]
        if t["lane"]=="gpu" and b.states[k] in ("done","negative"):
            z=b.receipt(k)
            start,end=z["started"],z["ended"]
            check(t["alone"] and abs(end-start-z["seconds"])<.05,"clock or exclusivity")
            spans.append((start,end,z["job"]["kind"],k))
    path=b.top/"usage.csv"
    check(b.files["usage.csv"]["sha256"]==sha(path),"device trace")
    with path.open("r",encoding="utf8") as fp:
        entries=list(csv.DictReader(fp))
    stamps=[]
    for row in entries:
        if row["gpu_tasks"]!="1" or not row["gpu_percent"] or not row["gpu_mib"]:
            continue
        stamp=datetime.fromisoformat(row["at"])
        n,g=float(row["gpu_percent"]),float(row["gpu_mib"])
        check(stamp.tzinfo is not None and 0<=n<=100 and g>=0,"sample")
        stamps.append((stamp.timestamp(),n,g))
    return dict(batch=name,**report(spans,stamps),input_sha256=sha(path),source=b.info(),
                scope="One-minute points with one active device owner. Reservation includes CPU checks and scoring.")


if __name__=="__main__":
    base,out,*names=sys.argv[1:]
    check(len(set(names))==len(names)>0 and all(k.isalnum() for k in names),"batch list")
    report_data={k:run(Path(base),k) for k in names}
    with Path(out).open("x",encoding="utf8",newline="\n") as f:
        json.dump(report_data,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    for name,z in report_data.items():
        print(name,z["job_count"],round(z["occupied_s"],2),round(z["span_s"],2),
              round(100*z["occupied_s"]/z["span_s"],2),z["samples"])
