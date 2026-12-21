"""Compare permanent identities through asynchronous arrivals and an actual process boundary."""
from pathlib import Path
import os
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_world_state import check,load,digest,save
from robofidelity.roster21 import Pool,requests


def compare(rows):
    ref=rows[0]
    differences=[]
    for item in rows:
        pool=Pool(requests(item["first"],item["scale"],item["policy"]!="fifo"),policy=item["policy"])
        pool.restore(item["history"])
        check(pool.complete() and len(pool.history)==item["scale"]*3 and
              all(len(row)==8 for row in pool.history),"service coverage")
        check(set(item["records"])==set(ref["records"]),"membership")
        for s,observed in item["records"].items():
            check(len(observed)==pool.tasks[int(s)].rounds,"quota")
            for u,(a,b) in enumerate(zip(ref["records"][s],observed,strict=True),1):
                check(a["update"]==b["update"]==u and a["seed"]==b["seed"]==int(s),"clock")
                if a!=b:
                    differences.append(dict(seed=int(s),update=u,policy=item["policy"],fields=[
                        k for k in a if a[k]!=b[k]],state=[k for k in a["state"] if a["state"][k]!=b["state"][k]]))
                    break
    return differences


def report(root,stem,labels):
    files=[root/"results"/(k+".json") for k in labels]
    rows=list(map(load,files))
    check(all(d["source"]==digest(ROOT/"tools/rf_blend_pool.py") for d in rows),"source")
    merged=rows[-1]
    resume=merged["previous"]
    path=root/"pool"/labels[-1]/"handoff.pt"
    check(resume and merged["pid"]!=resume["pid"] and digest(path)==resume["sha"] and
          merged["history"]==rows[-2]["history"],"cross-process boundary")
    diff=compare(rows)
    recs=rows[0]["records"]
    trials=[r for cases in recs.values() for r in cases]
    save(root/"results"/(stem+".json"),dict(schema="rf.blend.pool.1",source=digest(__file__),
          solver=digest(ROOT/"tools/rf_blend_pool.py"),roster=digest(ROOT/"robofidelity/roster21.py"),
          files={k:digest(f) for k,f in zip(labels,files,strict=True)},differences=diff,exact=not diff,
          assignments=[r["history"] for r in rows],processes=[r["pid"] for r in rows],resume=resume,
          seconds=[r["elapsed_s"]+(r["previous"]["seconds"] if r["previous"] else 0) for r in rows],
          fields=sorted(trials[0]["state"]),logs=sorted(trials[0]["fields"]),
          decisions=len(trials)*32*512,updates=len(trials),identities=len(recs),
          falls=sum(r["fields"]["counts"]["falls"] for r in trials),
          resets=sum(sum(r["fields"]["counts"][k] for k in ("falls","complete","partial","joint_limit_events")) for r in trials),
          scope="At PPO barriers. Diagnostics include frame and optimizer hashing. No production speed claim."))
    print("exact",not diff,"first",diff[:2],flush=True)
    check(not diff,"first different state retained")


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0","dedicated")
    report(Path(sys.argv[1]),sys.argv[2],sys.argv[3:])
