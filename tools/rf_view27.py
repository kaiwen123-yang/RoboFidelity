"""Build the self-contained Chinese evidence explorer from reviewed, tracked results."""
from pathlib import Path
import argparse
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"data/review27"
OUTPUT=ROOT/"docs/acceleration27.html"
TEMPLATE=Path(__file__).with_suffix(".html.in")


def subset(d,fields):
    return {k:d[k] for k in fields.split()}


def payload():
    sources={}
    def read(name):
        f=BASE/(name+".json")
        raw=f.read_bytes()
        sources[name]=hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    def optional(key):
        filename=key+"-results"
        if not (BASE/(filename+".json")).is_file():
            return None
        d=read(filename)
        if d["_evidence"]["report_job"]!=key:
            raise ValueError(key)
        return d
    source=read("overnight")
    p=read("paired")
    if p["input"]!=sources["overnight"]:
        raise ValueError("changed inputs")
    common=source["long"]
    ids=p["pairing"]["512"]["by_seed"]
    actors={}
    for s,comb in sorted(ids.items()):
        b=(int(s)-2319001)//24+1
        def one(c):
            m=common["arms"][f"graph-{b}-{c}"]
            return [*m["per_seed"][s],m["confirmations"].get(s,[None])[0],int(s) in m["accepted"]]
        actors[s]=[b,one(2),one(4),comb]
    ages={}
    for u,z in p["pairing"].items():
        ages[u]=dict(lost=z["lost"], gained=z["gained"], both=z["matrix"][-1][-1])
    data=dict(clock={str(b):p["clock"][f"graph-{b}-2"] for b in (1,2)}, ages=ages, actors=actors,
              scope=common["exact_02"], sources=sources, old_final=common["coarser_04"],
              panels=p["pairing"]["512"]["groups"], thresholds=json.loads(
              (ROOT/"config/acceleration.json").read_bytes())["quality"])
    data["forecast"]={k:v["mean"] for k,v in read("forecast")["rows"].items()}
    matched=read("native-results")
    d=read("margins")
    if d["mode"]!="native" or d["inputs"][0]["plan"]!=matched["inputs"][0]["plan"]:
        raise ValueError("selector sample drift")
    data["margins"]={}
    for age,entry in d["ages"].items():
        study=entry["native"]
        data["margins"][age]=dict(**subset(study,"quota observed windows"),
                methods={k:subset(row,"mae predicted") for k,row in study["methods"].items()})
    details=read("native-traces")
    physical=read("kernels-results")
    trials=read("route-traces")
    if (details["inputs"]!=sources["native-results"] or trials["inputs"]!=sources["kernels-results"]
            or not matched["complete"] or not physical["complete"]):
        raise ValueError("incomplete paired results")
    data["devices"]={k:dict(**cost,**trials["per_order"][k]) for k,cost in trials["clock"].items()}
    data["native"]={k:{arm:{field:subset(z[field]["versus_reference_pp"],"estimate interval95")
                     for field in ("strict","falls")} for arm,z in rows.items()}
                     for k,rows in matched["contrasts"].items()}
    data["screen"]={k:subset(v,"strict falls") for k,v in details["arms"].items()}
    history=read("platform-cases")
    data["context"]=read("platform-context")["exposure"]
    if history["context"]!=sources["platform-context"]:
        raise ValueError("changed scenarios")
    data["platform"]={}
    for name,roster in history["results"].items():
        z={}
        for k,q in roster.items():
            if "totals" in q:
                z[k]=dict(totals=q["totals"])
            else:
                z[k]={m:subset(r,"totals flips exposure success_pp") for m,r in q.items()}
        data["platform"][name]=z
    cross=read("cross-training")
    decomposed=read("subset")
    if (cross["receipt_sha256"]!=decomposed["source_receipt"] or not cross["report"]["eligible"]
            or cross["inputs"]["plan"]!=cross["verified_ledger"]["plan"]):
        raise ValueError("cross training source")
    data["cross"]={}
    for robot,trial in cross["report"]["results"].items():
        by_panel={}
        for phase, tables in trial["scores"].items():
            by_panel[phase]={}
            for name,values in tables.items():
                changes={k:dict(lost=v["lost"],gained=v["gained"],
                           success=subset(v["success"],"estimate interval95"),
                           unsafe=subset(v["unsafe"],"estimate interval95"))
                         for k,v in values["comparisons"].items()
                         if k in ("zero","ankle","periodic","stagger","fixed1","fixed2","mechanical","random")}
                by_panel[phase][name]=dict(**subset(values,"success unsafe bins timing"),comparisons=changes)
        data["cross"][robot]=dict(scores=by_panel,subset={age:row["mean"] for age,row in
                                                        decomposed["rows"][robot].items()})
    later=optional("joint64")
    if later:
        data["arms"]={k:subset(x,"accepted anchor batch both fall joint_limit nonfinite strict train_s exam_s returned_s order_s")
                      for k,x in later["arms"].items()}
        data["layout"]=later["layout"]
    data["hands"]={}
    data["hand_pairs"]={}
    for step,study in (("5",source["spin"]),("2",optional("hand"))):
        if study:
            data["hand_pairs"][step]={k:subset(x,"eligible ratio saving delivered t4") for k,x in
                                      study["arms"].items() if k.startswith("compare-")}
            data["hands"][step]={k:subset(x,"mode n retained scores t4 train_s complete_s confirmations")
                      for k,x in study["arms"].items() if k.startswith("train-")}
    scenes=read("hand-cases")
    data["spin_shift"]={k:v["totals"] for k,v in scenes["times"].items()}
    data["trials"]={}
    for key in ("delivery","joined","v3"):
        d=optional(key)
        if not d:
            continue
        groups={"B1":d["trial"]} if key=="v3" else d["cases"]
        for k,x in groups.items():
            data["trials"][k]=subset(x,"n retained train_s t6 full_s policies_per_h control reproducible") if x["available"] else None
        break
    return data


def render():
    data=json.dumps(payload(),sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)
    template=TEMPLATE.read_text(encoding="utf8")
    if template.count("__SIGNED_DATA__")!=1:
        raise ValueError("data slot")
    return template.replace("__SIGNED_DATA__",data.replace("<",r"\u003c")).encode("utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    if p.parse_args().check:
        if OUTPUT.read_bytes()!=render():
            raise SystemExit("dashboard drift")
    else:
        OUTPUT.write_bytes(render())
    print(OUTPUT.name,OUTPUT.stat().st_size)
