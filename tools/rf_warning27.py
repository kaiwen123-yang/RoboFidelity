"""On the frozen video cohort, count prospective warning times and subsequent outcomes separately."""
import json
from pathlib import Path
import sys


def warning(d):
    from statistics import median
    out={}
    for name,table in d["records"].items():
        out[name]={}
        for phase,indices in (("previous",(0,1)),("additional",(2,3))):
            records=[r for seed in d["actors"] for i in indices for r in table[str(seed)][i]]
            if name=="g1":
                # End of the first observed out-of-band action, before any terminal event.
                def hit(r):
                    return r[3]==0 and r[4]>=27 and r[5]==4 and (r[1]<0 or r[4]<r[1])
                selected=[r for r in records if hit(r)]
                risk=[r for r in records if r[3]==0]
                margin=[20*(r[1]-r[4]) for r in selected if r[1]>=0]
                out[name][phase]=dict(n=len(risk),failed=sum(r[1]>=0 for r in risk),
                          flagged=len(selected),true_positive=len(margin),
                          passed_despite=sum(r[0]>=10 for r in selected),
                          median_lead_ms=median(margin),min_lead_ms=min(margin))
            else:
                def hit(r):
                    return r[3]==-1 or r[3]>=16
                selected=[r for r in records if hit(r)]
                out[name][phase]=dict(n=len(records),missed=sum(r[0]<10 for r in records),
                          flagged=len(selected),true_positive=sum(r[0]<10 for r in selected),
                          passed_despite=sum(r[0]>=10 for r in selected),
                          touched_before_lift_failed=sum(r[0]<10 and not hit(r) for r in records))
    return out


if __name__ == "__main__":
    d = json.loads(Path(sys.argv[1]).read_bytes())
    print(json.dumps(warning(d),indent=2,sort_keys=True))
