"""Replay the four-kernel crossover against measured iteration intervals, offline."""
import hashlib
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT/"data/speed20/gpu"
DEST = ROOT/"data/joint20/cost.json"
TARGETS = ("iteration","gradient","hessian","cone")


def sample(step,tags,n,cap):
    live = step["active"]
    if not (live[0]==n and min(live)>0 and live==sorted(live,reverse=True) and cap<n):
        raise ValueError("invalid active set")
    index = -1
    total = eligible = 0.
    for k,dt in step["intervals"]:
        key = tags[k]
        total += dt
        if key=="line":
            index += 1
        if key in TARGETS and index>=0 and live[index]<=cap:
            eligible += dt
    if index+1!=len(live) or total<=0:
        raise ValueError("incomplete intervals")
    tail = [x for x in live if x<=cap]
    return dict(fraction=eligible/total,tail=len(tail),iterations=len(live),
                launch_slots_saved=(n-cap)*len(tail),launch_slots=n*len(live),
                active_work=sum(tail),all_work=sum(live),eligible_us=eligible,total_us=total)


def analyze():
    sources = {}
    def read(name):
        buf = (RAW/(name+".json")).read_bytes()
        sources[name] = hashlib.sha256(buf).hexdigest()
        return json.loads(buf)
    walls = [read("update-"+k+"_q50")["fraction"]["graph"] for k in ("L","N")]
    stages = {}
    for n in (512,2048,4096):
        src = read(f"stages-{n}")
        stages[str(n)] = {}
        for cap in (32,128,512,1024):
            if cap>=n:
                continue
            data = [sample(s,src["tags"],n,cap) for r in src["records"] for s in r["steps"]]
            def ratio(a,b):
                return sum(r[a] for r in data)/sum(r[b] for r in data)
            f = median(r["fraction"] for r in data)
            stages[str(n)][str(cap)] = dict(steps=len(data),tail_iteration_fraction=ratio("tail","iterations"),
                active_work_fraction=ratio("active_work","all_work"),logical_slot_reduction=ratio("launch_slots_saved","launch_slots"),
                median_eligible_time=f,pooled_eligible_time=ratio("eligible_us","total_us"),
                train_scenario_half=[f*t*.5 for t in sorted(walls)],
                train_scenario_free=[f*t for t in sorted(walls)])
    paired = read("confirmation-complete")["paired"]
    if len(paired)!=4 or any(r["protected"]["substeps"]!=r["matched"]["substeps"] for r in paired):
        raise ValueError("incomplete or unmatched")
    methods = {}
    for name in paired[0]:
        ratios = [r["protected"]["elapsed_s"]/r[name]["elapsed_s"] for r in paired]
        total = sum(r[name]["elapsed_s"] for r in paired)
        methods[name] = dict(split=sum(r[name]["split"] for r in paired), warnings=sum(r[name]["warnings"] for r in paired),
             seconds=total, steps=sum(r[name]["substeps"] for r in paired),
             median_saving_pct=100*(1-median(ratios)),wins=sum(x<1 for x in ratios),
             pooled_saving_pct=100*(1-sum(r["protected"]["elapsed_s"] for r in paired)/total))
    return dict(sources=sources,scenario_graph_shares=walls,eligible=stages,prior_four=methods,
                scope="Only target intervals at or below cap, no init. Median of 200 step shares. "
                      "Scenarios substitute historical graph shares, zero switching cost, "
                      "no extrapolation to actual joint training or assessment.")


if __name__=="__main__":
    out = analyze()
    if DEST.exists():
        if json.loads(DEST.read_bytes())!=out:
            raise ValueError("cost drift")
    else:
        DEST.write_bytes((json.dumps(out,indent=2,sort_keys=True)+"\n").encode())
    for k,d in out["eligible"]["4096"].items():
        print(k,{f:round(d[f],4) for f in ("logical_slot_reduction","active_work_fraction","median_eligible_time",
                                              "pooled_eligible_time")},d["train_scenario_half"])
