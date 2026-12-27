"""Audit matched inputs, actual per-iteration cost and case changes for continuous native Go2 training."""
from pathlib import Path
import json
import sys
import statistics

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_review27 as raw, rf_history27 as test
from tools.rf_pool import check,sha

CONTRASTS=(("metric","energy"),("energy","oldenergy"),("energy","periodic"),("energy","random"),
           ("energy","event"),("oldexchange","periodic"),("low","periodic"),("high","periodic"))
ORDER=("terminal","before","settled","speed","progress","position","switch","success")


def decode(z):
    import numpy as np
    check(z["out_of"]==60 and z["worlds"]==72 and not z["passes_rule"],"screen is not E12")
    flagbytes=np.frombuffer(bytes.fromhex(z["flags"]),dtype=np.uint8)
    flags=np.unpackbits(flagbytes.reshape(8,7),axis=0)
    mask=np.unpackbits(np.frombuffer(bytes.fromhex(z["mask"]),dtype=np.uint8))
    check(not flags[60:].any() and not mask[60:].any() and
          np.array_equal(mask[:60],flags[:60].all(1)) and int(mask.sum())==z["strict"],"compressed mask")
    check(len(z["reason"])==len(z["first"])==72 and
          all((n==600)==(w==0) for n,w in zip(z["first"],z["reason"],strict=True)),"clock")
    check(sum(int(w&1!=0) for w in z["reason"])==z["fall"] and
          sum(int(w&2!=0) for w in z["reason"])==z["joint_limit"],"failure")
    # Each set traverses three panels of twelve cases. The first two per panel never receive a stop.
    stop=[i for i in range(72) if i%12>=2]
    check(np.array_equal(flags[:60,0],[z["first"][i]==600 for i in stop]),"stop IDs")
    check([int(mask[:60].reshape(2,3,10)[:,j,:].sum()) for j in range(3)]==
          [z["panels"][k] for k in ("now","lag30","straight")],"individual panel")
    return [next((j for j,v in enumerate(bits) if not v),7) for bits in flags[:60]]


def analyze(base):
    r=raw.Batch(base,"history27")
    summary={}
    labels={}
    work={}
    inputs={}
    for arm in test.ARMS:
        workload=[]
        for seed in test.TEST:
            for i in test.ORDERS:
                key=f"{seed}-{i}-{arm}"
                tr=r.receipt("train-"+key)
                p=r.receipt("panel-"+key)
                x=r.receipt(f"pair-{seed}-{i}")["results"][arm]
                check(tr["job"]["arm"]==arm and tr["job"]["seed"]==seed and tr["job"]["order"]==i and
                      p["job"]["needs"]==["train-"+key],"actor binding")
                check(tr["weights"]==p["weights"]==r.files[f"runs/train-{key}/actor.pt"]["sha256"] and
                      p["actor"]==tr["rows"][-1]["actor"]==x["actor"],"actor")
                origin=tr["job"]["parent"],tr["initial"],[a["noise"] for a in tr["rows"]]
                check(inputs.setdefault(seed,origin)==origin,"initial conditions or private noise")
                perm=[a["permutation"] for a in tr["rows"]]
                check(inputs.setdefault((seed,i),perm)==perm,"permutation")
                high={"high":16384,"low":0}.get(arm,4096)
                steps=high*100+(16384-high)*20
                check(x["substeps"]==20*steps and x["world_actions"]==20*high and
                      len(tr["rows"])==20 and all(z["step"]==j and z["high"]==high and z["substeps"]==steps
                                                  for j,z in enumerate(tr["rows"],1)),"budget")
                z=p["score"]
                check([x["strict"],x["falls"],x["limits"]]==[z["strict"],z["fall"],z["joint_limit"]],"score")
                labels[arm,seed,i]=(decode(z),z)
                workload.append(dict(rollout=sum(y["rollout_s"] for y in tr["rows"]),
                                     choice=sum(y["selection_s"] for y in tr["rows"]),
                                     learn=sum(y["learn_s"] for y in tr["rows"]),
                                     training_falls=sum(y["fall"] for y in tr["rows"]),
                                     iterations=sum(y["newton"] for y in tr["rows"]),
                                     last_training_reward=tr["rows"][-1]["reward"]))
        work[arm]=dict(median={k:statistics.median(z[k] for z in workload) for k in workload[0]},
                       strict=sum(labels[arm,s,i][1]["strict"] for s in test.TEST for i in test.ORDERS),
                       falls=sum(labels[arm,s,i][1]["fall"] for s in test.TEST for i in test.ORDERS))
    check(all(inputs[s,0]!=inputs[s,1] for s in test.TEST),"independent permutations")
    for candidate,opponent in CONTRASTS:
        grid=[[0]*8 for _ in range(8)]
        differences={}
        for s in test.TEST:
            strict=[]
            falls=[]
            for i in test.ORDERS:
                x,p=labels[candidate,s,i]
                y,q=labels[opponent,s,i]
                for a,b in zip(y,x,strict=True):
                    grid[a][b]+=1
                strict.append(p["strict"]-q["strict"])
                falls.append(p["fall"]-q["fall"])
            differences[s]=dict(strict=strict,falls=falls)
        def count(k):
            rows=[d[k] for d in differences.values()]
            return dict(higher=sum(sum(z)>0 for z in rows),equal=sum(sum(z)==0 for z in rows),
                        lower=sum(sum(z)<0 for z in rows),sign_reversal=sum(x*y<0 for x,y in rows))
        lost=grid[-1][:7]
        gained=[v[-1] for v in grid[:7]]
        check(sum(map(sum,grid))==2880 and sum(gained)-sum(lost)==work[candidate]["strict"]-work[opponent]["strict"],
              "case differences")
        summary[candidate+"-vs-"+opponent]=dict(strict=count("strict"),falls=count("falls"),
                by_subject=differences,old_to_new=grid,lost=lost,gained=gained)
    return dict(arms=work,contrasts=summary,order=ORDER,source=r.info(),
                inputs=sha(ROOT/"data/review27/native-results.json"),updates=24*2*10*20,
                scope="CPU, 24 independent parent identities. Time within concurrent jobs is descriptive only.")


if __name__=="__main__":
    z=analyze(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("x",encoding="utf8",newline="\n") as out:
        json.dump(z,out,sort_keys=True,allow_nan=False,separators=(",",":"))
        out.write("\n")
    for k,v in z["contrasts"].items():
        print(k,sum(v["lost"]),sum(v["gained"]),v["strict"])
