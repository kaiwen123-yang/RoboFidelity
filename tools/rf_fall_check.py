"""Reconcile first failures, posture summaries and fixed-controller repeatability."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data/rf_fall15"


def load(f):
    return json.loads(f.read_bytes())


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def check_termination(a):
    times, causes = a["first"], a["reason"]
    require(len(times)==len(causes)==384,"missing positions")
    require(all(0<=t<=600 and ((t==600)==(why==0)) for t,why in zip(times,causes)),"bad termination")
    count = sum(bool(w&1) for w in causes)
    require(a["falls"]==count==sum(a["group_falls"].values()),"fall totals")
    require(count==a["height_only"]+a["tilt_only"]+a["both"],"threshold totals")
    require(a["completed"]==sum(t==600 for t in times),"completion")
    require(all(len(x)==count for x in a["first_fall_values"].values()),"posture alignment")
    require(a["joint"]==sum(bool(w&2) for w in causes) and
            a["nonfinite"]==sum(bool(w&4) for w in causes),"invalid nonfall totals")
    if count:
        t=statistics.median((i+1)*.02 for i,w in zip(times,causes) if w&1)
        require(abs(t-a["fall_seconds"][2])<1e-8,"clock")


def reconcile():
    from tools.rf_long_summary import verify_cases, MATRIX
    stock=ROOT/"data/rf_cross15"
    r=load(stock/"summary.json")
    require(r["solver"]=="stock" and r["matrix"]==MATRIX and
            not any(r["construction_calls"].values()),"unexpected hooks")
    require(r["script"]==digest(ROOT/"tools/rf_cross15.py") and
            r["panel_script"]==digest(ROOT/"tools/rf_long_eval.py"),"cross source")
    for m in r["models"]:
        f=stock/(m["name"]+".json")
        base=load(ROOT/"data/rf_long_eval"/f.name)
        y=load(f)
        require(m["sha256"]==digest(f) and y["actor"]==base["actor"] and
                y["checkpoint"]==base["checkpoint"],"wrong crossover identity")
        verify_cases(y)
    rows={}
    for seed in (23017,23018,23019):
        name="fall15a" if seed==23017 else f"fall{seed}"
        x=load(DATA/f"{name}.json")
        q=load(DATA/f"front{seed}.json")
        require(x["seed"]==q["seed"]==seed and q["matrix"]==x["matrix"],"inputs")
        require(x["script"]==q["analysis"]==digest(ROOT/"tools/rf_fall15.py"),"screen source")
        require(q["script"]==digest(ROOT/"tools/rf_front15.py"),"joint source")
        require(q["input"]==x["weights"][1],"changed actor")
        for row in (*x["arms"].values(),*q["arms"].values()):
            check_termination(row)
        for model in ("fixed","stock"):
            arm=x["arms"][model]
            check=load(ROOT/f"data/rf_long_eval/{model}-8015.json")
            require(arm["falls"]==check["all384"]["fall"] and
                    all(arm[k][64:]==check["cases"][k] for k in ("first","reason")),"wrong control")
        for src,dest in (("fixed","mean"),("noise100","all")):
            require(all(x["arms"][src][k]==q["arms"][dest][k] for k in ("first","reason")),
                    "front control mismatch")
        rows[seed]={name:value["falls"] for name,value in q["arms"].items()}
    closed=load(DATA/"closedT.json")
    require(closed["script"]==digest(ROOT/"tools/rf_closed_tolerance.py") and
            closed["runner"]==digest(ROOT/"tools/rf_curve_eval.py"),"closed loop source")
    for key, settings in closed["arms"].items():
        original=load(ROOT/"data/rf_curve15"/(key+".json"))
        require(closed["matched_baselines"][key] and settings["8"]["trace_sha256"]==
                original["trace_sha256"],"control changed")
        for setting,trial in settings.items():
            require(trial["actor"]==original["actor"],"actor drift")
            cases=trial["cases"]
            require(trial["all384"]["fall"]==sum(bool(x&1) for x in cases["reason"]),"closed-loop totals")
            if setting=="8":
                continue
            diff=closed["contrasts"][key][setting]
            pairs=Counter((x&1,y&1) for x,y in zip(original["cases"]["reason"],cases["reason"],strict=True))
            require((diff["added"],diff["removed"],diff["both"])==
                    (pairs[0,1],pairs[1,0],pairs[1,1]),"transition counts")
    return rows


def raw_report(path):
    import numpy as np
    expected=load(DATA/"fall15a.json")
    require(digest(path)==expected["raw_sha256"],"wrong raw data")
    result={}
    with np.load(path,allow_pickle=False) as z:
        buf=z["values"]
        warnings=z["warning"]
        fields=z["fields"].tolist()
        require(buf.shape==(600,16*384,13) and len(fields)==13,"panel shape")
        for lane,name in enumerate(z["arms"].tolist()):
            sl=slice(384*lane,384*(lane+1))
            y={k:buf[:,sl,i] for i,k in enumerate(fields)}
            row=expected["arms"][name]
            first=np.array(row["first"])
            active=np.arange(600)[:,None]<=first
            bad=(y["height"]<.12)|(y["up"]<.36)
            require(np.array_equal(first,np.where(bad.any(0),bad.argmax(0),600)),"first fall "+name)
            require((warnings[:,sl]&active).any(axis=0).sum()==row["warn_worlds"],"warnings")
            t=first[first<600]
            j=np.flatnonzero(first<600)
            for k,values in row["first_fall_values"].items():
                np.testing.assert_allclose(y[k][t,j],values,atol=1e-6,rtol=0)
            def crossing(k):
                hit=(y[k]>.25)&active
                return np.where(hit.any(0),hit.argmax(0),600)[j]
            nose,side=crossing("nose_down"),crossing("roll_sine")
            result[name]=dict(falls=len(t),pitch_first=int((nose<side).sum()),
                              same_sample=int(((side==nose)&(nose<600)).sum()),
                              side_first=int((side<nose).sum()),right_at_fall=int((y["roll_sine"][t,j]>0).sum()))
    return result


if __name__=="__main__":
    import sys
    sys.path.insert(0,str(ROOT))
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path)
    args=p.parse_args()
    print(json.dumps(reconcile(),indent=2))
    if args.raw:
        print(json.dumps(raw_report(args.raw),indent=2))
