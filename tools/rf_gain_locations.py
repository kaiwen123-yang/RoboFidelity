"""Check the causal contact candidate filter and selected corrections on new Go2 windows."""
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
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_gain_report import BASE,read_bundle,ARM
from tools.rf_world_state import STARTS,TEST,check,load,save,key,digest
from tools.rf_gain_queue import UNSEEN
from robofidelity.six import TH


def locate(folder,files):
    output={}
    for axis,ref in (("N","T"),("L","Q")):
        tally=Counter()
        selected={k:Counter() for k in ARM if k not in ("high","low")}
        for u in UNSEEN:
            path=folder/f"gain-{u}.zip"
            proof=load(BASE/"bundles"/f"gain-{u}.json")
            check(digest(path)==proof["sha256"] and proof["size"]==path.stat().st_size,"archive")
            with zipfile.ZipFile(path) as z:
                check(len(z.namelist())==17 and json.loads(z.read("design.json"))==files["design.json"],"raw panel")
                for seed in TEST:
                    for panel in (2,3):
                        name=key(seed,u,panel)
                        r=files["receipts/"+name+".json"]
                        data=z.read("raw/"+name+".npz")
                        check(json.loads(z.read("receipts/"+name+".json"))==r and
                              hashlib.sha256(data).hexdigest()==r["file"],"input")
                        with np.load(io.BytesIO(data),allow_pickle=False) as a:
                            check(hashlib.sha256(a["state"].tobytes()).hexdigest()==r["state_sha256"] and
                                  a["time"].tolist()==[i+j for i in STARTS for j in range(32)],"parent")
                            loaded=a["hist"].min(2)>=TH
                            sg=a["sg"]
                            gate=(a["cmd"][...,0]!=0)&(((sg==-1)&loaded[...,0]&loaded[...,3]) |
                                                     ((sg==1)&loaded[...,1]&loaded[...,2]))
                            low,high,truth,fine=[a[k+"_swap"] for k in (axis,"H",ref,"F")]
                            stable=fine==truth if axis=="L" else np.ones_like(gate)
                            changed=low!=high
                            def smooth(k):return a[k+"_parts"].astype(float)[...,[0,2,3,4]].sum(-1)
                            dlow=(smooth(axis)-smooth(ref))**2
                            dhigh=(smooth("H")-smooth(ref))**2
                            ds=dlow-dhigh
                            bootlow=((a[axis+"_boot"]-a[ref+"_boot"]).astype(float))**2
                            boothigh=((a["H_boot"]-a[ref+"_boot"]).astype(float))**2
                            tally["term_changes"]+=int(np.sum(a[axis+"_term"]!=a["H_term"]))
                            tally["reset_count"]+=r["resets"]
                        marks=dict(help=stable&changed&(high==truth),hurt=stable&changed&(low==truth),
                                   unstable=(~stable)&changed)
                        tally.update(eligible=int(gate.sum()),changed=int(changed.sum()),miss=int((~gate&changed).sum()),
                                     rows=gate.size,continuous_low=float(dlow.sum()),
                                     boot_low=float(bootlow.sum()))
                        for label,x in marks.items():tally[label]+=int(x.sum())
                        rows=[b for b in files["score/"+name+".json"]["blocks"] if b["axis"]==axis]
                        for k,c in selected.items():
                            raw=b"".join(bytes.fromhex(b["whole"][k]) for b in rows)
                            m=np.unpackbits(np.frombuffer(raw,dtype="u1")).reshape(-1,16).astype(bool)
                            check(m.shape==changed.shape and np.all(m.sum(1)==4),"quota")
                            c["allocated"]+=int(m.sum())
                            c["continuous_reduction"]+=float(ds[m].sum())
                            c["boot_reduction"]+=float((bootlow-boothigh)[m].sum())
                            for label,x in marks.items():c[label]+=int((x&m).sum())
        check(tally["rows"]==61440 and tally["miss"]==0,"candidate coverage")
        for result in selected.values():
            check(result["allocated"]==15360,"different method budget")
            result["boot_reduction_fraction"]=result["boot_reduction"]/max(tally["boot_low"],1.e-12)
            result["continuous_reduction_fraction"]=result["continuous_reduction"]/max(tally["continuous_low"],1.e-12)
        output[axis]=dict(totals=tally,choices=selected)
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    y=locate(args.folder,read_bundle(args.folder,"evaluation"))
    if args.write:save(BASE/"locations.json",y)
    else:
        ref=load(BASE/"locations.json")
        for k,v in y.items():
            check(v["totals"]==ref[k]["totals"],"counts")
            for name,z in v["choices"].items():
                check(all(np.isclose(x,ref[k]["choices"][name][j],rtol=1.e-10,atol=1.e-12)
                          for j,x in z.items()),"score")
    for k,v in y.items():print(k,v["totals"])
