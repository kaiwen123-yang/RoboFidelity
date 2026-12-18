"""Rebuild held-out paired metrics from the per-world release, on CPU with the stdlib."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics as s
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from tools.rf_world_state import DEV,TEST,SEEDS,STARTS,UPDATES,check,load,digest,key

BASE=ROOT/"data/worlds"
RULES=("force","event","speed","td","energy","signed")
ALL=(*RULES,"shuffled","rnd0","rnd1","rnd2","rnd3","merged","best_swap","known_td")
CLOSED=(*RULES,"shuffled","rnd0")
CHANNELS=("only_track","only_exchange","only_hold","only_termination","only_bootstrap","only_label")


def stat(arr):
    vals=sorted(arr)
    check(len(vals)>0 and all(math.isfinite(x) for x in vals),"finite samples")
    return dict(median=s.median(vals),mean=s.mean(vals),p90=vals[math.ceil(.9*len(vals))-1],
                maximum=vals[-1],nonzero=sum(x>1.e-12 for x in vals))


def masks(bits,quota=4):
    raw=bytes.fromhex(bits)
    check(len(raw)==64 and all(int.from_bytes(raw[i:i+2],"big").bit_count()==quota
                               for i in range(0,64,2)),"allocation count")
    return raw


def aggregate(rows,pins,methods):
    # Average permutations inside each window, then keep seeds paired.
    out={}
    for pin in pins:
        cells={}
        for method in methods:
            cells[method]={}
            for metric in ("delta_pct","absolute","kl"):
                z=[s.mean(perm[pin][method][metric] for perm in perms) for _,_,_,perms in rows]
                by_seed={str(k):s.median(v for (seed,_,_,_),v in zip(rows,z) if seed==k) for k in TEST}
                by_u={str(u):s.median(v for (_,step,_,_),v in zip(rows,z) if step==u) for u in UPDATES}
                cells[method][metric]=dict(**stat(z),seeds=by_seed,stages=by_u)
        pairs={}
        for method in methods:
            if method=="signed": continue
            delta=[]
            flip=0
            for seed,u,start,perms in rows:
                diff=[d[pin]["signed"]["delta_pct"]-d[pin][method]["delta_pct"] for d in perms]
                delta.append(s.mean(diff))
                flip+=int(min(diff)<0<max(diff))
            paired={str(k):s.median(v for (seed,_,_,_),v in zip(rows,delta) if seed==k) for k in TEST}
            pairs[method]=dict(signed_wins=sum(q<0 for q in delta),losses=sum(q>0 for q in delta),
                               permutation_flips=flip,median_diff=s.median(delta),paired_seeds=paired)
        out[pin]=dict(metrics=cells,signed_vs=pairs)
    return out


def read_evidence(path):
    if path.is_dir():
        def read(file):return (path/file).read_bytes()
    else:
        reader=zipfile.ZipFile(path)
        check(len(reader.namelist())==len(set(reader.namelist()))==198,"evidence size")
        check(digest(path)==load(BASE/"bundles/world-evidence.json")["sha256"],"release integrity")
        read=reader.read
    def get(file):return json.loads(read(file))
    def sha(file):return hashlib.sha256(read(file)).hexdigest()
    check(sha("design.json")==digest(BASE/"design.json"),"design")
    for k,h in get("design.json")["inputs"].items():
        check(digest(ROOT/k)==h,"input changed")
    model=get("models/signed.json")
    check(model["dev"]==list(DEV) and model["test"]==list(TEST) and
          model["inputs"]==sha("design.json") and model["source"]==digest(ROOT/"tools/rf_world_rank.py"),
          "model split")
    for k,folder,seeds,script in (("states","receipts",SEEDS,"state"),("swaps","swaps",SEEDS,"ppo"),
                                  ("results","results",TEST,"rank"),("paths","paths",TEST,"paths")):
        index=get(k+".json")
        check(index==load(BASE/(k+".json")),"queue record changed")
        check(not index["failed"] and len(index["records"])==8*len(seeds),"incomplete")
        for seed in seeds:
            for u in UPDATES:
                for panel in (0,1):
                    name=key(seed,u,panel)
                    filename=f"{folder}/{name}.json"
                    check(index["records"][name]==sha(filename),"record hash")
                    r=get(filename)
                    check((r["seed"],r["update"],r["panel"])==(seed,u,panel) and
                          r["source"]==digest(ROOT/f"tools/rf_world_{script}.py"),"identity")
                    if k=="states":
                        check(not r["trial"] and r["parent_repeats"]==320 and r["probe_actions"]==2560 and
                              not r["warnings"] and r["design"]==sha("design.json") and
                              r["checkpoint"]==get("design.json")["checkpoints"][str(seed)][str(u)],"parent")
                    else:
                        ref="swaps" if k=="results" else "receipts"
                        check(r["input"]==sha(f"{ref}/{name}.json"),"data provenance")
                        if k=="swaps":
                            check(r["perm"]==27101 and len(r["runs"])==10,"swap block")
                            if seed in DEV:check(model["receipts"][name]==sha(filename),"labels")
                        else:check(r["model"]==sha("models/signed.json"),"frozen scorer")
    check(len(model["receipts"])==32,"training data")
    check(model==load(BASE/"models/signed.json"),"model mismatch")
    return get


def summarize(get):
    summary=dict(schema="rf.world.summary.v1",dev=DEV,test=TEST,axes={})
    records=[get("receipts/"+key(seed,u,p)+".json") for seed in SEEDS for u in UPDATES for p in (0,1)]
    summary["parents"]={k:sum(r[k] for r in records) for k in ("probe_actions","parent_repeats","resets","warnings")}
    summary["terminals"]={k:sum(r["terminal"][k] for r in records) for k in ("L","H","F","Q","N","T")}
    for axis,ref in (("L","Q"),("N","T")):
        rows=[];closed=[];phys=[];rates=defaultdict(list);swaps=[];seat=[];best=[]
        events=defaultdict(Counter)
        for seed in TEST:
            for u in UPDATES:
                for p in (0,1):
                    name=key(seed,u,p)+".json"
                    raw=get("swaps/"+name)
                    samples={b["start"]:b for b in raw["runs"] if b["axis"]==axis}
                    matched=[b for b in get("results/"+name)["results"] if b["axis"]==axis]
                    check([r["start"] for r in matched]==list(STARTS),"windows")
                    for r in matched:
                        check(r["ref"]==ref and set(r["selected"])==set(ALL) and
                              [q["perm"] for q in r["perms"]]==[27101,27102],"control set")
                        for b in r["selected"].values():masks(b)
                        start=r["start"]
                        source=samples[start]
                        check(source["repeat"] and source["ref"]==ref and len(source["swaps"])==32,"repeated")
                        obs=[perm["errors"] for perm in r["perms"]]
                        check(source["home"]==obs[0]["strict"]["rnd0"],"base")
                        best.append(obs[0]["strict"]["best_swap"]["relative2"]<source["home"]["relative2"])
                        for j,q in enumerate(source["swaps"]):
                            gain=source["home"]["relative2"]-q["after"]["relative2"]
                            scale=gain/(source["home"]["relative2"]+q["after"]["relative2"]+1.e-16)
                            check(q["tick"]==j and q["drop"]!=q["add"] and gain==q["gain"]
                                  and scale==q["scaled"],"paired label")
                            swaps.append(scale)
                            if abs(scale)<=1.e-8:continue
                            for rule in RULES:
                                sign=r["predictions"][rule][j]
                                check(sign in (-1,0,1),"predicted sign")
                                rates[rule].append((seed,.5 if sign==0 else float(sign*gain>0),sign==0,abs(scale)))
                        rows.append((seed,u,start,obs));phys.append(r["physics"])
                        for perm in obs:
                            random=[perm["strict"]["rnd"+str(j)]["delta_pct"] for j in range(4)]
                            seat.append((perm["strict"]["merged"]["delta_pct"]<perm["strict"]["rnd0"]["delta_pct"],
                                         perm["strict"]["signed"]["delta_pct"]<s.mean(random)))
                    closed_rows=[c for c in get("paths/"+name)["results"] if c["axis"]==axis]
                    check([c["start"] for c in closed_rows]==([64,224] if p==0 else [160,288,352]),"closed windows")
                    for c in closed_rows:
                        d=c["scores"]
                        check(set(d)==set(CLOSED)|{"high","low"},"closed arms")
                        for k,v in d.items():
                            quota=16 if k=="high" else 0 if k=="low" else 4
                            masks(v["mask"],quota)
                            check(v["fine"]==32*quota,"closed quota")
                            events[k].update({w:v[w] for w in ("falls","limits","exchange","held")})
                            events[k]["speed_mae_sum"]+=v["speed_mae"]
                        closed.append((seed,u,c["start"],[{pin:{m:r[pin] for m,r in d.items()}
                                                           for pin in ("strict","original")}]))
        check((len(rows),len(closed),len(swaps))==(160,80,5120),"counts")
        ranks={}
        for k,v in rates.items():
            strong=[x[1] for x in v if x[3]>.01]
            ranks[k]=dict(accuracy=s.mean(x[1] for x in v),ties=sum(x[2] for x in v),
                          stronger=s.mean(strong) if strong else None,strong_count=len(strong),
                          by_seed={str(k):s.mean(x[1] for x in v if x[0]==k) for k in TEST})
        methods=("high","low",*ALL,*CHANNELS,*(("Hraw","Lraw","F") if axis=="L" else ()))
        summary["axes"][axis]=dict(target=ref,windows=len(rows),closed_windows=len(closed),
            effects=aggregate(rows,("strict","original","fine") if axis=="L" else ("strict","original"),methods),
            closed=aggregate(closed,("strict","original"),("high","low",*CLOSED)),
            closed_events=events,
            physical={k:sum(x[k] for x in phys) if k.startswith("changed_") or k in ("command_stop","restart")
                      else s.mean(x[k] for x in phys) for k in phys[0]},
            swaps=dict(count=len(swaps),improve=sum(x>1.e-8 for x in swaps),worse=sum(x< -1.e-8 for x in swaps),
                 negligible=sum(abs(x)<=1.e-8 for x in swaps),accuracy=ranks,can_improve=sum(best),
                 merged_win_first=sum(x[0] for x in seat[0::2]),merged_win_second=sum(x[0] for x in seat[1::2]),
                 signed_vs_mean_random=sum(x[1] for x in seat)))
    return summary


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence",type=Path)
    cli.add_argument("--write",type=Path)
    a=cli.parse_args()
    report=summarize(read_evidence(a.evidence))
    result=json.dumps(report,ensure_ascii=False,indent=1,allow_nan=False)+"\n"
    if a.write:
        with a.write.open("x",encoding="utf8",newline="\n") as f:f.write(result)
    else:check(load(BASE/"summary.json")==json.loads(result),"summary")
    print("verified",report["parents"])
