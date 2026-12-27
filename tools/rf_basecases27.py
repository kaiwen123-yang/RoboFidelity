"""Locate baseline control losses hidden by aggregate success rates on the same G1 and Franka cases."""
from pathlib import Path
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_review27 as audit, rf_platform26 as study
from tools.rf_pool import check,read,sha

POINTS=("initial_eval",*map(str,study.POINTS))


def cases(rows):
    check([row["scenario"] for row in rows]==list(study.EVAL) and
          all(v["trials"]==48 and v["step_ms"]==1. and len(v["hold"])==48 and
              v["success"]==sum(t>=10 for t in v["hold"]) for v in rows),"control protocol")
    return [int(t>=10) for z in rows for t in z["hold"]],sum(z["unsafe"] for z in rows)


def paired(x,y):
    """Same row in both groups, no interpretation as independent repeated control episodes."""
    check(x.keys()==y.keys()==set(study.SEEDS),"cohort")
    values,changes={},[]
    for s in study.SEEDS:
        a,b=x[s],y[s]
        check(len(a[0])==len(b[0])==96,"96 scenarios")
        diff=[v-u for u,v in zip(a[0],b[0],strict=True)]
        changes.append(diff)
        values[str(s)]=[sum(a[0]),sum(b[0]),diff.count(-1),diff.count(1),a[1],b[1]]
    totals=list(map(sum,zip(*values.values(),strict=True)))
    check(totals[1]-totals[0]==totals[3]-totals[2],"case balance")
    per_case={name:[q.count(step) for q in zip(*changes,strict=True)] for name,step in (("lost",-1),("gained",1))}
    ctr=[q for q in zip(*changes,strict=True)]
    def col(i):
        return [[v[i]*100/96 for v in values.values()]]
    return dict(totals=totals,identities=values,flips=per_case,
                ever_lost=sum(-1 in v for v in ctr),ever_gained=sum(1 in v for v in ctr),
                both_signs=sum(-1 in v and 1 in v for v in ctr),
                success_pp=audit.summary(col(0),col(1)),fail_pp=audit.summary(col(4),col(5)))


def scenarios():
    """Read the fixed development command generator. No policy outputs are available here."""
    from robofidelity import cross22 as lib
    from robofidelity.platform26 import residual
    lib.t.set_num_threads(1)
    task=residual()
    records={}
    for name in study.AGENTS:
        env=lib.Native(name,48,1)
        rows=[]
        for panel in study.EVAL:
            ctx=task(env,slice(0,48),panel,"cpu")
            q,v=ctx.starts(lib.t.ones(48,dtype=lib.t.bool))
            env.reset(lib.t.ones(48,dtype=lib.t.bool),q,v)
            check(not bool(ctx.observe()[:,-2:].any()),"latent command")
            coords=ctx.kick if name=="g1" else (q[:,9:11]-ctx.home[9:11])*1000
            amp=coords.square().sum(1).sqrt() if name=="g1" else coords.abs().amax(1)
            for i in range(48):
                rows.append([panel,i,*coords[i].tolist(),float(amp[i])])
        records[name]=rows
    return dict(exposure=records,columns=["panel","case_index","x","y","amplitude"],
                protocol=dict(g1="N, Euclidean horizontal force",panda="mm, max absolute XY error"),
                inputs={k:sha(ROOT/k) for k in ("robofidelity/cross22.py","robofidelity/platform26.py",
                        "tools/rf_cross_challenge.py","data/cross22/models/manifest.json")})


def stratify(records,contexts):
    for robot,rows in records.items():
        levels=(65,125) if robot=="g1" else (12,24)
        bins=[sum(z[-1]>l for l in levels) for z in contexts["exposure"][robot]]
        check(len(bins)==96 and set(bins)=={0,1,2},"case groups")
        for q in rows.values():
            for z in (q.values() if "totals" not in q else [q]):
                groups=[]
                for i in range(3):
                    ids=[j for j,b in enumerate(bins) if i==b]
                    flips=[sum(z["flips"][label][j] for j in ids) for label in ("lost","gained")]
                    groups.append([len(ids),*flips])
                check([sum(v) for v in zip(*groups,strict=True)]==[96,*z["totals"][2:4]],"bin totals")
                z["exposure"]=groups


def run(base):
    source=audit.Batch(base,"platform26")
    result={}
    for robot in study.AGENTS:
        learned={ms:{k:{} for k in POINTS} for ms in (1,2)}
        control={}
        evidence={}
        ref=None
        for seed in study.SEEDS:
            for ms in (1,2):
                k=f"{robot}-ppo-{ms}-{seed}"
                r=source.receipt(k)
                check(r["decisions"]==262144 and r["job"]["robot"]==robot and
                      r["job"]["seed"]==seed and r["job"]["ms"]==ms,"input")
                if ref is None:
                    ref=r["zero"]
                check(r["zero"]==ref and evidence.setdefault(seed,r["initial"])==r["initial"],"controller")
                control[seed]=cases(r["zero"])
                for u in POINTS:
                    learned[ms][u][seed]=cases(r[u] if u=="initial_eval" else r["scores"][u])
            check(learned[1]["initial_eval"][seed]==learned[2]["initial_eval"][seed],"initial outcome drift")
        result[robot]={u:dict(fine_vs_control=paired(control,learned[1][u]),
                              coarse_vs_control=paired(control,learned[2][u]),
                              coarse_vs_fine=paired(learned[1][u],learned[2][u]))
                        for u in POINTS}
        for ms,name in ((1,"fine"),(2,"coarse")):
            result[robot][name+"_448_to_512"]=paired(learned[ms]["448"],learned[ms]["512"])
    contexts=read(ROOT/"data/review27/platform-context.json")
    check(all(sha(ROOT/p)==h for p,h in contexts["inputs"].items()),"source functions")
    stratify(result,contexts)
    return dict(source=source.info(),panels=study.EVAL,context=sha(ROOT/"data/review27/platform-context.json"),columns=["old","new","lost","gained","old_unsafe","new_unsafe"],
                cases=96,results=result,scope="Twelve policy starts, repeated fixed control. Survival marks only at 1 ms. CPU diagnostics.")


if __name__=="__main__":
    if sys.argv[1:]==["--scenarios"]:
        print(json.dumps(scenarios(),sort_keys=True,allow_nan=False,separators=(",",":")))
        raise SystemExit(0)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    result=run(args.root)
    with args.output.open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,sort_keys=True,allow_nan=False,separators=(",",":"))
        f.write("\n")
    for name,x in result["results"].items():
        print(name,x["512"]["fine_vs_control"]["totals"],x["fine_448_to_512"]["totals"])
