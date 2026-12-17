"""Offline validation and paired summary of the 8015 checkpoint curves."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_curve_inputs as curve

DIR = ROOT/"data/rf_curve15"
ANALYSIS = DIR/"analysis.json"
TIMING = ("no_stop","before_stop","stopped","after_restart")
CAUSE = ("height_only","tilt_only","both")
MATRIX = "20646db1f5c6269ce1ff2f764c038b471f80f05320bc6a671e37ba0a41de41c2"
N,T = 384,600


def read(file):
    return json.loads(file.read_bytes())


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def require(ok,label):
    if not ok:
        raise ValueError(label)


def f32(x):
    return struct.unpack("<f",struct.pack("<f",x))[0]


def cause(height,up):
    """Match the original float32 comparisons, including exact threshold ties."""
    return int(height<f32(.12))+2*int(up<f32(.36))


def compare(a,b):
    """Pair by scheduled world. A bit counts the first terminal's fall flag."""
    require(len(a)==len(b)==N,"unpaired worlds")
    cross = [0]*4
    for x,y in zip(a,b,strict=True):
        cross[(x&1)*2+(y&1)] += 1
    return dict(zip(("neither","new","removed","both"),cross,strict=True))


def verify_row(row,meta,stop,restart):
    name = meta["name"]
    for k in ("name","train","seed","update","actor","initial","schedule","source","checkpoint"):
        require(row[k]==meta[k], name+" "+k)
    require(0<=row["max_target_error_rad"]<3e-5,"action/target mismatch")
    fields = row["cases"]
    require(all(len(a)==N for a in fields.values()),"bad denominator")
    first,reasons = fields["first"],fields["reason"]
    for k,fmt in (("first","q"),("reason","i")):
        require(sha256(struct.pack("<384"+fmt,*fields[k])).hexdigest()==row["trace_sha256"][k],
                name+" "+k+" signature")
    stages = dict.fromkeys(TIMING,0)
    causes = dict.fromkeys(CAUSE,0)
    times = []
    for j,(t,code) in enumerate(zip(first,reasons,strict=True)):
        require(0<=t<=T and 0<=code<=7 and ((code==0)==(t==T)),name+" terminal")
        f = fields["fall_cause"][j]
        h,u,angle = (fields[k][j] for k in ("z_m","up","tilt_deg"))
        require(0<=f<=3 and bool(code&1)==bool(f),"invalid cause")
        if h is not None and u is not None:
            require(f==cause(h,u),name+" inconsistent fall threshold")
            require(abs(math.degrees(math.acos(max(-1.,min(1.,u))))-angle)<1.e-4,
                    name+" angle")
            require(fields["min_z_m"][j]<=h and fields["max_tilt_deg"][j]>=angle,name+" live extrema")
            if not f:
                require(fields["min_z_m"][j]>=f32(.12) and
                        fields["max_tilt_deg"][j]<=math.degrees(math.acos(f32(.36)))+1.e-4,
                        name+" earlier fall")
        else:
            require(code&4,"missing finite measurement")
        if f:
            times.append((t+1)*.02)
            causes[CAUSE[f-1]] += 1
            stage = 0 if stop[j]<0 else 1 if t<stop[j] else 2 if t<restart[j] else 3
            stages[TIMING[stage]] += 1
    totals = row["all384"]
    require(totals["n"]==N and totals["completed"]==first.count(T)
            and totals["failed"]==N-first.count(T) and totals["warnings"]>=0,name+" totals")
    for k,mask in (("fall",1),("joint_limit",2),("nonfinite",4)):
        require(totals[k]==sum(bool(x&mask) for x in reasons),name+" reason counts")
    require(stages==row["stages"] and causes==row["causes"],name+" group totals")
    values = row["first_fall_seconds"]
    if times:
        require(len(values)==5 and all(math.isclose(values[i],v,rel_tol=0.,abs_tol=1e-12) for i,v in
                                       zip((0,2,4),(min(times),median(times),max(times)),strict=True)),
                name+" time")
    else:
        require(values==[],name+" time without falls")
    for lag in (0,1,5,25):
        window = row["fall_windows"][str(lag)]
        require(window["n"]==sum(bool(c&1) and t>=lag for c,t in zip(reasons,first)),name+" lag")
        for k in ("height_m","tilt_deg","angular_speed"):
            require(window[k]==sorted(window[k]) and len(window[k])==(5 if window["n"] else 0),
                    name+" quantiles")
    if row["update"]==512:
        old = read(ROOT/"data/rf_long_eval"/(row["train"]+"-8015.json"))
        require(old["checkpoint"]==row["checkpoint"] and old["actor"]==row["actor"],name+" anchor")
        actual = dict(all384=totals==old["all384"],first=sum(x!=y for x,y in
                      zip(first[64:],old["cases"]["first"],strict=True)),
                      reason=sum(x!=y for x,y in zip(reasons[64:],old["cases"]["reason"],strict=True)))
        require(actual==row["anchor"],name+" anchor reporting")
    else:
        require(row["anchor"] is None,name+" unexpected anchor")
    return dict(**totals, **causes, **stages,
                median_fall_s=median(times) if times else None,
                mean_observed_s=sum(min(t+1,T) for t in first)*.02/N,
                anchor=row["anchor"])


def build():
    inputs = read(curve.TABLE)
    curve.validate(inputs)
    report = read(DIR/"summary.json")
    require(report["schema"]=="rf.curve15.eval.v1" and report["script"]==digest(ROOT/"tools/rf_curve_eval.py")
            and report["runner"]==digest(ROOT/"tools/rf_long_eval.py")
            and report["inputs"]==digest(curve.TABLE),"source digest")
    require(report["matrix"]==MATRIX and report["solver"]=="fixed" and report["panel"]=="straight"
            and report["training_updates"]==0,"evaluation identity")
    require([report[k] for k in ("mujoco","mjwarp","warp")]==["4.0.0","4.0.0","1.20.0"]
            and all(report["construction_calls"][k]>0 for k in ("order","cone","grad")),"backend")
    require([k["name"] for k in report["models"]]==[name for w in report["waves"] for name in w["names"]]
            and all(w["worlds"]==N*len(w["names"]) and w["loop_s"]>0 for w in report["waves"]),"waves")
    stop,restart = report["stop"],report["restart"]
    require(len(stop)==len(restart)==N and stop[:64]==restart[:64]==[-1]*64,"control count")
    for label in ("fixed","stock"):
        f = ROOT/"data/rf_long_eval"/(label+"-8015.json")
        require(report["anchors"][f.name]==digest(f),"terminal receipt")
        previous = read(f)["cases"]
        require(previous["stop"]==stop[64:] and previous["restart"]==restart[64:],"schedule alignment")
    out = dict(schema="rf.curve15.summary.v1",source=digest(DIR/"summary.json"),rows={},paired={})
    retained = {}
    for i,(meta,entry) in enumerate(zip(inputs["models"],report["models"],strict=True)):
        name = meta["name"]
        path = DIR/(name+".json")
        require(entry["name"]==name and digest(path)==entry["sha256"],name+" file")
        row = read(path)
        require(row["lane"]==i%report["batch"] and row["all384"]==entry["all384"]
                and row["anchor"]==entry["anchor"],name+" lane")
        out["rows"][name] = verify_row(row,meta,stop,restart)
        retained[name] = row["cases"]["reason"]
    for i,n in enumerate(curve.UPDATES):
        out["paired"][str(n)] = compare(retained["stock-"+str(n)],retained["fixed-"+str(n)])
        if i:
            for label in ("fixed","stock"):
                name = f"{label}-{n}"
                out["rows"][name]["from_previous"] = compare(
                    retained[f"{label}-{curve.UPDATES[i-1]}"],retained[name])
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save",action="store_true")
    result = build()
    if parser.parse_args().save:
        with ANALYSIS.open("x",encoding="utf8",newline="\n") as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
            stream.write("\n")
    else:
        require(read(ANALYSIS)==result,"changed aggregation")
    for name,row in result["rows"].items():
        print(name,row["fall"],row["height_only"],row["tilt_only"],row["both"],
              row["median_fall_s"],row["anchor"])
