"""Verify all eight public Go2 NPZ bundles and count paired signal changes."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from tools.rf_world_state import load,digest,check,save,key,UPDATES,SEEDS,TEST,DEV,STARTS,N

BASE=ROOT/"data/worlds"


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def analyze(folder):
    specs=load(BASE/"design.json")
    groups={g:Counter() for g in ("development","test")}
    for p in (0,1):
        for u in UPDATES:
            name=f"worlds-{u}-{p}"
            proof=load(BASE/"bundles"/(name+".json"))
            path=folder/(name+".zip")
            check(sha(path.read_bytes())==proof["sha256"] and path.stat().st_size==proof["size"],"raw digest")
            with zipfile.ZipFile(path) as z:
                check(len(z.namelist())==17 and sha(z.read("design.json"))==digest(BASE/"design.json"),"identity")
                for seed in SEEDS:
                    k=key(seed,u,p)
                    r=json.loads(z.read("receipts/"+k+".json"))
                    raw=z.read("raw/"+k+".npz")
                    check(sha(raw)==r["file"] and r["checkpoint"]==specs["checkpoints"][str(seed)][str(u)]
                          and r["source"]==specs["inputs"]["tools/rf_world_state.py"] and not r["trial"]
                          and r["design"]==digest(BASE/"design.json") and (r["seed"],r["update"],r["panel"])==
                          (seed,u,p),"trajectory hash")
                    g=groups["test" if seed in TEST else "development"]
                    with np.load(io.BytesIO(raw),allow_pickle=False) as source:
                        a={k:source[k] for k in source.files}
                    check(sha(a["state"].tobytes())==r["state_sha256"] and
                          a["state"].shape==(160,N,207) and all(np.isfinite(x).all() for x in a.values()),"states")
                    check(a["time"].tolist()==[i+j for i in STARTS for j in range(32)],"wrong times")
                    g.update(panels=1,decisions=a["clock"].size,stopped=int((a["cmd"][...,0]==0).sum()),
                             restart=int((a["cmd"][...,2]>0).sum()),repeats=r["parent_repeats"])
                    for i in range(160):
                        if i%32 and not a["H_term"][i-1].any():
                            check(np.array_equal(a["H_q"][i-1],a["q"][i]) and
                                  np.array_equal(a["H_v"][i-1],a["v"][i]) and
                                  np.array_equal(a["H_force"][i-1],a["hist"][i,:,1:]),"history mismatch")
                    for k in "LHNFQT":
                        for signal in ("term","lock","swap"):
                            g[k+"_"+signal]+=int(a[k+"_"+signal].sum())
                    for x,y in (("L","H"),("N","H"),("H","T"),("H","F"),("F","Q"),("H","Q"),
                                ("L","Q"),("N","T"),("Lraw","L"),("Hraw","H"),("Lraw","Hraw")):
                        prefix=x+"-"+y
                        d=a[x+"_parts"].astype(float)-a[y+"_parts"]
                        swap=a[x+"_swap"]!=a[y+"_swap"]
                        g[prefix+"_swap"]+=int(swap.sum())
                        g[prefix+"_lock"]+=int((a[x[0]+"_lock"]!=a[y[0]+"_lock"]).sum())
                        td2=d.sum(-1)**2
                        g[prefix+"_td2"]+=float(td2.sum())
                        g[prefix+"_td2_on_swap"]+=float(td2[swap].sum())
                        g[prefix+"_label2"]+=float(((a[x+"_label"]-a[y+"_label"])**2).sum())
                    for low,ref in (("L","Q"),("N","T")):
                        changed=a[low+"_swap"]!=a["H_swap"]
                        trusted=(a["F_swap"]==a["Q_swap"]) if low=="L" else np.ones_like(changed)
                        good=changed & trusted & (a["H_swap"]==a[ref+"_swap"])
                        bad=changed & trusted & (a[low+"_swap"]==a[ref+"_swap"])
                        g[low+"_switch_improved"]+=int(good.sum())
                        g[low+"_switch_worsened"]+=int(bad.sum())
                        g[low+"_switch_uncertain"]+=int((changed & ~trusted).sum())
    for stats in groups.values():
        check(stats["panels"]==32 and stats["decisions"]==81920,"group size")
    return dict(schema="rf.world.signals.v1",records=groups)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("--write",action="store_true")
    a=cli.parse_args()
    result=analyze(a.directory)
    dst=BASE/"signals.json"
    if a.write:save(dst,result)
    else:
        original=load(dst)
        for g,values in result["records"].items():
            check(all(np.isclose(original["records"][g][k],x,rtol=1.e-9,atol=1.e-12) for k,x in values.items()),
                  "signals mismatch")
    print(json.dumps(result["records"]["test"],indent=1))
