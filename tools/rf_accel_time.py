"""Count actual qualified deliveries, retaining failures and nonchronological evaluation order."""
import json
import hashlib
from pathlib import Path
import sys
from statistics import mean

POINTS=tuple(range(64,513,64))


def check(cond,key):
    if not cond:
        raise ValueError(key)


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def summarize(marks,clock):
    check(sorted(marks)==list(POINTS) and sorted(clock)==list(POINTS),"eight checkpoints required")
    pairs=[u for u in POINTS[1:] if marks[u-64] and marks[u]]
    if not pairs:
        return dict(start=None,confirm=None,observed_s=None,first_pair_receipt_s=None)
    # The first pair in update order may not be the first one evaluated.
    ready=lambda u:max(clock[u-64],clock[u])
    return dict(start=pairs[0]-64,confirm=pairs[0],observed_s=min(map(ready,pairs)),
                first_pair_receipt_s=ready(pairs[0]))


def wave(root,name):
    p=root/"analysis"/(name+".json")
    record=root/"records"/p.name
    a=read(p)
    r=read(record)
    check(a["wave"]==name and sha(record)==a["train"] and r["clock"]["rc"]==0,"record")
    start=r["clock"]["started"]
    timestamps={}
    controls={}
    for u in POINTS:
        entry=a["scores"][str(u)]
        path=root/"scores"/f"{name}-{u}.time"
        e=read(path)
        check(e["wave"]==name and e["step"]==u and e["rc"]==0 and sha(path)==entry["timer"]
              and e["score"]==entry["score"]==sha(path.with_suffix(".json")),"receipt")
        timestamps[u]=e["finished"]-start
        check(timestamps[u]>0,"nonpositive time")
        controls[u]=entry["rows"]
    results={}
    for s in map(str,r["seeds"]):
        outcomes={}
        for u in POINTS:
            row=controls[u][s]
            outcomes[u]=bool(row["passed"]>=816 and min(row[k] for k in ("straight","now","lag30"))>=256
                             and row["fall"]<=11 and not row["joint_limit"] and not row["nonfinite"])
            check(outcomes[u]==row["attained"],"wrong qualification")
        results[s]=dict(**summarize(outcomes,timestamps),final=outcomes[512],
                        passed=[u for u in POINTS if outcomes[u]])
    check(len(results)==8,"lanes")
    return dict(source=sha(p),record=sha(record),arm=a["arm"],results=results,seconds=timestamps,
                train_s=a["training_s"],eval_s=a["eval_s"],end_s=max(timestamps.values()),
                fixed_cost_s=a["training_s"]+a["eval_s"])


def report(rows):
    arms=sorted({row["arm"] for row in rows.values()})
    horizon=min(row["end_s"] for row in rows.values())
    table={}
    for arm in arms:
        subset=[r for r in rows.values() if r["arm"]==arm]
        lanes=[x for row in subset for x in row["results"].values()]
        check(len(lanes)==16 and len(subset)==2,"pairing")
        arrivals=[x["observed_s"] for x in lanes if x["observed_s"] is not None]
        cost=sum(row["end_s"] for row in subset)
        table[arm]=dict(lanes=len(lanes),confirmed=len(arrivals),terminal=sum(x["final"] for x in lanes),
                        failed=len(lanes)-len(arrivals),wall_s=cost,
                        per_wall_hour=3600*len(arrivals)/cost,arrivals_by_horizon=sum(t<=horizon for t in arrivals),
                        restricted_s=mean(min(horizon,x["observed_s"] or horizon) for x in lanes))
    return dict(horizon_s=horizon,by_method=table)


def build(base):
    rows={f.stem:wave(base,f.stem) for f in sorted((base/"analysis").glob("c0[12]-*.json"))}
    check(len(rows)==26,"expected 26 past waves")
    return dict(source=sha(Path(__file__)),waves=rows,**report(rows),
                scope="observed readiness from training process start to two successful evaluations; "
                      "no extrapolation to early stopping, isolated GPU time or verified publication")


if __name__=="__main__":
    source=Path(sys.argv[1])
    if source.is_file():
        saved=read(source)
        check(saved["source"]==sha(Path(__file__)),"program changed")
        check(all(saved[k]==v for k,v in report(saved["waves"]).items()),"aggregation drift")
    else:
        saved=build(source)
        with Path(sys.argv[2]).open("x",encoding="utf8") as out:
            json.dump(saved,out,sort_keys=True,allow_nan=False)
            out.write("\n")
    print("horizon",saved["horizon_s"])
    for k,v in saved["by_method"].items():
        print(k,v["confirmed"],v["arrivals_by_horizon"],round(v["per_wall_hour"],3))
