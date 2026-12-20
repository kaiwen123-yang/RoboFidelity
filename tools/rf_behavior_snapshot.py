"""Audit closed waves only. Report paired uncertainty by seed and cost by wave."""
from pathlib import Path
import sys
import json
import argparse
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_world_state import load,digest,check
from tools.rf_behavior_eval import summarize
from tools.rf_behavior_review import truth
from tools.rf_behavior_campaign import ARMS,ORDER
from tools.rf_six_report import first_pair


def estimate(values):
    x=np.asarray(values,dtype=float)
    rng=np.random.default_rng(20261220)
    means=x[rng.integers(0,len(x),(20000,len(x)))].mean(1)
    return dict(n=len(x),mean=float(x.mean()),positive=int((x>0).sum()),negative=int((x<0).sum()),
                ci=np.quantile(means,[.025,.975]).tolist(),
                omit_range=[float(f(x)) for f in (np.min,np.max)] if len(x)==1 else
                           [float(f((x.sum()-x)/(len(x)-1))) for f in (np.min,np.max)])


def collect(root,b):
    out=[]
    for w in sorted((root/"review").glob(f"c{b:02d}-*.json")):
        name=w.stem
        a=load(root/"analysis"/w.name)
        record=root/"records"/w.name
        rec=load(record)
        r=load(w)
        check(rec["design"]==digest(root/"design.json") and a["train"]==digest(record) and
              set(a["scores"])==set(map(str,ORDER)) and rec["total_decisions"]==67108864 and
              rec["clock"]["rc"]==0 and r["wave"]==name,"wave")
        for u in ORDER:
            p=root/"scores"/f"{name}-{u}.json"
            v=a["scores"][str(u)]
            timer=p.with_suffix(".time")
            check(digest(p)==v["score"] and digest(timer)==v["timer"] and load(timer)["rc"]==0,"receipt")
            rows=summarize(load(p),rec,u)
            check({str(k):v for k,v in rows.items()}==v["rows"],"E12 masks")
        probe=load(root/"checks"/f"{name}-probe384.json")
        for s in rec["seeds"]:
            k=str(s)
            final=a["scores"]["512"]["rows"][k]
            prev=a["scores"]["384"]["rows"][k]
            flags={u:a["scores"][str(u)]["rows"][k]["attained"] for u in ORDER}
            pair=first_pair(flags)
            check(pair==r["seeds"][k]["hits"],"attainment")
            f=rec["forecasts"]["384"]
            check(384<=f["at_update"]<512 and f["created"]<rec["clock"]["ended"],"late forecast")
            predictions=f["rows"][k]["estimates"]
            errors={key:[100*abs(v-y) for v,y in zip(pred,truth(final),strict=True)] for key,pred in
                    dict(predictions,carry=truth(prev)).items()}
            check(errors==r["seeds"][k]["forecast"]["384"]["error_pp"],"forecast")
            check(probe["seeds"][k]["checkpoint"]==f["rows"][k]["checkpoint"],"probe")
            out.append(dict(block=b,arm=a["arm"],seed=s,final=final,previous=prev["passed"],confirmed=pair,
                            train_s=a["training_s"],cost_s=a["training_s"]+a["eval_s"],errors=errors,
                            checkpoint=rec["learners"][k]["checkpoints"]["512"]["checkpoint"],
                            probe=probe["seeds"][k],review=digest(w)))
    return out


def report(rows):
    arms={}
    for r in rows:arms.setdefault(r["arm"],{})[r["seed"]]=r
    table={}
    def mean(xs):return float(np.mean(list(xs)))
    for arm,d in arms.items():
        n=len(d)
        checks=[r["final"] for r in d.values()]
        table[arm]=dict(n=n,train=mean(x["train_s"] for x in d.values()),cost=mean(x["cost_s"] for x in d.values()),
            rates={k:100*mean(x[k] for x in checks)/(1152 if k=="fall" else 960)
                for k in ("passed","fall","before","unfinished","restart","settle","exchange","straight","now","lag30")},
            hits=sum(r["attained"] for r in checks),confirmed=sum(r["confirmed"] is not None for r in d.values()),
            zero=sum(r["passed"]==0 for r in checks),warnings=sum(r["warnings"] for r in checks))
        for key in ("straight","now","lag30"):table[arm]["rates"][key]*=3
    comparisons={}
    for m,d in arms.items():
        if m=="high":continue
        refs=["high"]
        if m.endswith(("guard","outcome")):refs.extend(m[:2]+x for x in ("event","td","random"))
        for ref in refs:
            if ref not in arms:continue
            y=arms[ref]
            keys=sorted(set(d)&set(y))
            if not keys:continue
            delta={}
            for field in ("passed","fall","before","unfinished","settle","restart","exchange"):
                delta[field]=estimate([100*(d[k]["final"][field]-y[k]["final"][field])/
                                       (1152 if field=="fall" else 960) for k in keys])
            for field in ("train_s","cost_s"):
                delta[field+"_saving_pct"]=100*(1-sum(d[k][field] for k in keys)/sum(y[k][field] for k in keys))
            comparisons[m+"-"+ref]=delta
    # Use only complete arm pairs across included blocks for pooled blind diagnostics.
    seeds=sorted({r["seed"] for r in rows})
    common=[k for k,v in arms.items() if len(v)==len(seeds)]
    err={}
    for field in (0,1):
        k=("passed","fall")[field]
        def error(mode,s):
            return mean(arms[m][s]["errors"][mode][field] for m in common)
        err[k]={mode:mean(error(mode,s) for s in seeds) for mode in rows[0]["errors"]}
        err[k]["all_minus_history"]=estimate([error("all",s)-error("history",s) for s in seeds])
    probes={}
    for axis in ("N","L"):
        losses=[arms[m][s]["probe"][axis] for m in common for s in seeds]
        av={k:mean(r[k] for r in losses) for k in losses[0]}
        probes[axis]={k:100*(1-v/av["uniform_expectation"]) for k,v in av.items()}
    return dict(waves=len(rows)//8,policies=len(rows),seeds=seeds,table=table,paired=comparisons,
                common=common,mae384_pp=err,probe384_reduction_pct=probes)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--blocks",type=int,nargs="+",default=[1,2])
    opt=cli.parse_args()
    rows=[r for b in opt.blocks for r in collect(opt.root,b)]
    results=report(rows)
    opt.out.write_text(json.dumps(dict(summary=results,rows=rows,source=digest(__file__)),allow_nan=False,sort_keys=True)+"\n")
    print(len(rows),results["common"],results["mae384_pp"],results["probe384_reduction_pct"])
    for k,v in results["table"].items():
        print(k,v["n"],*(round(v["rates"][field],2) for field in ("passed","fall","before","unfinished","settle","restart")),
              v["confirmed"],round(v["train"]),round(v["cost"]))
