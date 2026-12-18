"""Check whether pre-step rules locate beneficial exchange-label changes on test seeds."""
import argparse
from collections import Counter,defaultdict
import hashlib
import io
import json
from pathlib import Path
import statistics as stats
import sys
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from tools.rf_world_state import TEST,UPDATES,STARTS,check,load,save,key
from tools.rf_world_summary import BASE,ALL,CHANNELS,read_evidence
from robofidelity.six import TH

def measure(folder,get):
    output={}
    for axis,ref in (("L","Q"),("N","T")):
        hits={k:Counter() for k in ALL}
        totals=Counter()
        gate=Counter()
        buckets=defaultdict(lambda:defaultdict(list))
        for p in (0,1):
            for u in UPDATES:
                with zipfile.ZipFile(folder/f"worlds-{u}-{p}.zip") as source:
                    for seed in TEST:
                        name=key(seed,u,p)
                        receipt=get(f"receipts/{name}.json")
                        binary=source.read("raw/"+name+".npz")
                        check(receipt["file"]==hashlib.sha256(binary).hexdigest(),"panel")
                        with np.load(io.BytesIO(binary),allow_pickle=False) as z:
                            low,hi,fine,target=[z[k+"_swap"] for k in (axis,"H","F",ref)]
                            sign=z["sg"]
                            moving=z["cmd"][...,0]!=0
                            loaded=z["hist"].min(2)>=TH
                            possible=moving & (((sign==-1)&loaded[...,0]&loaded[...,3]) |
                                               ((sign==1)&loaded[...,1]&loaded[...,2]))
                            lock_possible=(~moving)&(z["held"]>=91)
                            lock_change=z[axis+"_lock"]!=z["H_lock"]
                        changed=low!=hi
                        gate.update(actions=changed.size,opportunities=int(possible.sum()),
                                    overflowing_ticks=int((possible.sum(1)>4).sum()),
                                    differing=int(changed.sum()),missed=int((changed & ~possible).sum()),
                                    hold_candidates=int(lock_possible.sum()),hold_changes=int(lock_change.sum()),
                                    hold_missed=int((lock_change & ~lock_possible).sum()))
                        stable=(fine==target) if axis=="L" else np.ones_like(changed)
                        cases=dict(help=changed & stable & (hi==target),hurt=changed & stable & (low==target),
                                   ambiguous=changed & ~stable)
                        for k,x in cases.items():totals[k]+=int(x.sum())
                        r=[v for v in get(f"results/{name}.json")["results"] if v['axis']==axis]
                        check([v["start"] for v in r]==list(STARTS),"selection")
                        for rule in ALL:
                            raw=b"".join(bytes.fromhex(b["selected"][rule]) for b in r)
                            chosen=np.unpackbits(np.frombuffer(raw,np.uint8)).reshape(-1,16).astype(bool)
                            check((chosen.sum(1)==4).all(),"budget")
                            for k,x in cases.items():
                                hits[rule][k]+=int((chosen&x).sum())
                        for b in r:
                            bucket="swap_changed" if b["physics"]["changed_swap"] else "same_swap"
                            for k in (*CHANNELS,"low"):
                                err=stats.mean(a["errors"]["original"][k]["delta_pct"] for a in b["perms"])
                                buckets[bucket][k].append(err)
        out={k:dict(n=len(v["low"]),median_delta_pct={label:stats.median(zz) for label,zz in v.items()})
             for k,v in buckets.items()}
        output[axis]=dict(eligible=totals,selected=hits,conditional=out,pre_action_gate=gate)
    return dict(schema="rf.world.locations.v1",axes=output)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    result=measure(args.directory,read_evidence(args.directory/"world-evidence.zip"))
    if args.write:save(BASE/"locations.json",result)
    else:check(load(BASE/"locations.json")==json.loads(json.dumps(result)),"location drift")
    print(json.dumps(result,ensure_ascii=False))
