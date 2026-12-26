"""Retrospective audit of existing receipts only. No training, dispatch or re-evaluation."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics as st

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/review26"


def read(p):
    return json.loads(p.read_bytes())


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def delivery(arms,base,candidate):
    blocks=[]
    for i in (1,2):
        a,b=(arms[f"b{i}-{k}"] for k in (base,candidate))
        require(a["final_per_seed"]==b["final_per_seed"],"changed end scores")
        require({k:u for k,(u,_) in a["confirmations"].items()}==
                {k:u for k,(u,_) in b["confirmations"].items()},"different confirmation")
        t,z=[sorted(v for _,v in x["confirmations"].values()) for x in (a,b)]
        require(math.isclose(max(t),a["to_k_s"]) and math.isclose(max(z),b["to_k_s"]),"delivery times")
        blocks.append(dict(k=len(t),reference=t,candidate=z,
                           relative_saving_pct=[100*(1-y/x) for x,y in zip(t,z,strict=True)]))
    t,z=(sum(q[k][-1] for q in blocks) for k in ("reference","candidate"))
    common=min(b["k"] for b in blocks)
    return dict(blocks=blocks,ratio=t/z,seconds=[t,z],saving_pct=100*(1-z/t),
                common_k_saving_pct=[100*(1-sum(b["candidate"][j] for b in blocks)/
                                           sum(b["reference"][j] for b in blocks)) for j in range(common)])


def quality(arms,reference,candidate):
    """Hold the two observed blocks fixed. Resample the 24 paired identities inside each."""
    import numpy as np
    gen=np.random.default_rng(261226)
    strata=[]
    counters=[]
    for block in (1,2):
        a,b=(arms[f"b{block}-{k}"] for k in (reference,candidate))
        keys=sorted(a["final_per_seed"])
        require(len(keys)==24 and keys==sorted(b["final_per_seed"]),"different sample")
        groups=[set(q["confirmations"]) for q in (a,b)]
        counters.append(dict(common=sorted(groups[0]&groups[1]),lost=sorted(groups[0]-groups[1]),
                             gained=sorted(groups[1]-groups[0])))
        x,y=(np.array([q["final_per_seed"][k][:2] for k in keys]) for q in (a,b))
        require(all(q["final"]["joint_limit"]==q["final"]["nonfinite"]==0 for q in (a,b)),"safety")
        for s,q in ((x,a),(y,b)):
            require(list(s.sum(0))==[q["final"]["strict"],q["final"]["fall"]],"denominators")
        strata.append((y-x)*100./np.array([960,1152]))
    draws=sum(x[gen.integers(0,24,(20000,24))].mean(1) for x in strata)/2
    diff=np.vstack(strata)
    out={}
    for j,name in enumerate(("strict","fall")):
        out[name]=dict(mean_pp=float(diff[:,j].mean()),by_block_pp=[float(x[:,j].mean()) for x in strata],
                       percentile95_pp=np.quantile(draws[:,j],[.025,.975]).tolist(),
                       increased=int((diff[:,j]>0).sum()),decreased=int((diff[:,j]<0).sum()),
                       tied=int((diff[:,j]==0).sum()))
    return dict(confirmed=counters,**out)


def allocation(data):
    """Reconstruct sign changes from raw triplets instead of counting permutations as new seeds."""
    summary={}
    for k,layer in data["layers"].items():
        scores=layer["actor_sse"]
        arms=scores["per_parent_orders"]
        delta=[[x-y for x,y in zip(s,r,strict=True)] for s,r in zip(arms["signed"],arms["random"],strict=True)]
        require(len(delta)==16 and all(len(q)==3 for q in delta),"parent sample")
        lower=sum(max(q)<0 for q in delta)
        flips=sum(min(q)<0<max(q) for q in delta)
        ref=scores["signed_against"]["random"]
        require(flips==ref["flips"] and lower==ref["all_orders_lower"],"permutation check")
        summary[k]=dict(ratio=ref["ratio"],interval=ref["ratio_interval"],flips=flips,stable_lower=lower,
                        mean_lower=sum(st.mean(row)<0 for row in delta))
    return summary


def systems(bridge,fleet):
    rows=bridge["measurements"]
    paired=[]
    for b in (1,2):
        a,c=(rows[f"r{b}-{arm}-10"] for arm in ("signed","periodic"))
        require(a["work"]==c["work"]==24*512*32*12 and
                a["routing"]["attempts"]==c["routing"]["attempts"]==188743680,"intended work")
        paired.append(dict(candidate=a["inside_s"],periodic=c["inside_s"],
            overhead_pct=100*(a["inside_s"]/c["inside_s"]-1),
            replays=[a["routing"]["replayed"],c["routing"]["replayed"]]))
    x,y=[sum(q[k] for q in paired) for k in ("candidate","periodic")]
    mixed={}
    for k in ("independent","waves","sort","refill","both"):
        raw=[q[k] for q in fleet["layouts"].values()]
        require(len(raw)==2 and all(z["work"]==3604480 and z["changed"]==0 and not z["judge_delta"]
                                      for z in raw),"mixed identity")
        mixed[k]=dict(wall_s=sum(q["wall_s"] for q in raw),mean_wait_s=st.mean(q["wait_s"] for q in raw),
                      useful_fraction=sum(q["work"] for q in raw)/sum(q["executed"] for q in raw))
    for k,z in mixed.items():
        z["both_saving_pct"]=100*(1-mixed["both"]["wall_s"]/z["wall_s"])
    return dict(arms=paired,overhead_pct=100*(x/y-1),mixed=mixed)


def hand(root):
    """Frozen first-seed LEAP Hand tasks included in the dated review. Incomplete cohort."""
    reg=read(DATA/"handgpu26.json")
    out={}
    for key in ("u1-spin-base-5","u1-spin-base-2","u1-spin-motion-5","u1-spin-motion-2",
                "u1-reorient-base-5","u1-reorient-base-2"):
        files=[root/"receipts"/(k+".json") for k in (key,"native-"+key)]
        train,judge=map(read,files)
        for z in (train,judge):
            require(z["plan"]==reg["plan"] and z["job"]==reg["jobs"][z["id"]] and z["eligible"]
                    and z["job"]["seed"]==2693001,"frozen hand protocol")
        require(judge["job"]["needs"]==[key] and train["decisions"]==512*32*1024,"parent")
        hist={}
        for u in (0,128,256,384,448,512):
            rows=judge["scores"][str(u)]
            require([q["scenario"] for q in rows]==[2687801,2698102],"hand cases")
            for q in rows:
                x=q["per_case"]
                require(q["n"]==32 and q["judge_ms"]==1 and q["task"]==train["job"]["task"],"judge")
                for i in range(32):
                    retained=not x["drop"][i] and x["hold"][i]>=10 and not x["limited"][i]
                    motion=(x["support_yaw"][i]>=math.pi and x["tip_changes"][i]>=2
                            if q["task"]=="spin" else x["goals"][i]>=1)
                    require((retained and motion)==x["qualified"][i],"per-case validity")
                require(sum(x["qualified"])==q["success"] and sum(x["drop"])==q["drop"] and
                        sum(x["limited"])==q["limit"],"counts")
            hist[str(u)]={name:[q[name] for q in rows] for name in ("success","drop","held","limit","goals")}
        out[key]=dict(inside_s=train["inside_s"],warnings=train["warning_counts"],history=hist,
                      initial=train["initial"],sha256=[hashlib.sha256(f.read_bytes()).hexdigest() for f in files])
    require(len({q["initial"] for q in out.values()})==1,"initialization")
    return out


def audit(hand_source):
    import numpy as np
    keys=["long","bridge-results","fleet-results","value-results","mechanism-results","handgpu26"]
    d={k:read(DATA/(k+".json")) for k in keys}
    for k in ("bridge","fleet","value","mechanism"):
        row=d[k+"-results"]
        require(read(DATA/(k+"26.json"))["plan"]==row["plan"]==row["release"]["plan"],"plan binding")
    x=d["long"]["arms"]
    batches=d["mechanism-results"]["table"]
    second={k:z["event"]["first"].count(2) for k,z in batches.items()}
    return dict(scope="Retrospective development audit. No formal B3. Hand data cover only the named first-seed runs.",
            version=np.__version__,quality_resampling="20000 paired draws within each of two 24-seed blocks, default_rng(261226), 2.5/97.5 percentiles. No timing inference.",
            v3=delivery(x,"v8","v24"),tile=delivery(x,"ref02","tile02"),
            cross=quality(x,"v8","tile02"),signed_vs_random=allocation(d["value-results"]),
            second_action=second,systems=systems(d["bridge-results"],d["fleet-results"]),
            first_hand_seed=hand(hand_source))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("hand",type=Path,help="handgpu26 root with original receipts, live or extracted")
    p.add_argument("out",type=Path)
    a=p.parse_args()
    obj=audit(a.hand)
    if a.out.exists():
        require(read(a.out)==obj,"unexpected change")
    else:
        a.out.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n",
                         encoding="utf8",newline="\n")
    print("Verified",a.out)
