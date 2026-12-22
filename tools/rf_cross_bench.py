"""Isolated direct throughput ladders. Never construct a B3 result from partial methods."""
import argparse
from pathlib import Path
import os
import sys
import subprocess
import time
from statistics import mean
import json
import hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_pool import check,read,sha,write

PRIOR="f37e3479f1f46dd462863c76c9b7ffbc23f7b1c682cc95ea63572b7540e55efd"
HISTORICAL=4.737524076697537
BUDGET=12
RUNS={"B0":(4,1),"B1":(3,8),"B1repeat":(3,8),"v3w12":(2,12),"v3w24":(1,24),
      "wide40":(1,24),"wide42":(1,24),"step10":(1,24)}
CROSS=("independent","fixed","dynamic")
EXTRA=("contact",*CROSS)


def graph(folder):
    tasks=[]
    rows={}
    for i in (1,2):
        order=list(RUNS)+list(EXTRA)
        for name in (order if i==1 else reversed(order)):
            key=f"u{i}-{name}"
            rows[key]=dict(name=name,block=i,seed=1876001+(i-1)*24,updates=BUDGET)
            tasks.append(dict(id=key,asks=key,stage="Go2" if name in RUNS else "Newton" if name=="contact" else "Mixed",
                lane="gpu",alone=True,tries=1,done="receipts/"+key+".json",ok=[["verified","==",True]],
                run=["{scripts}/py42","-B","-u","{repo}/tools/rf_cross_bench.py","run","{root}",key]))
    sources="tools/rf_cross_bench.py tools/rf_cross_v3.py tools/rf_cross_pool.py tools/rf_cross_cuda.py tools/rf_lanes.py tools/rf_pool.py robofidelity/cross22.py robofidelity/contact22.cu tools/rf_six_train.py robofidelity/rf_train.py robofidelity/six.py scripts/p08/v3_many.py scripts/p08/fast_vector.py scripts/p08/v2_batch.py tools/rf_wide.py data/cross22/models/manifest.json".split()
    return dict(schema="rf.lanes.v1",root=str(folder),repo=str(ROOT),jobs=rows,tasks=tasks,strict_edges=True,
        names=dict(scripts=str(folder.parent.parent/"next22/bin")),capacity=dict(cores=1,gpu=1,judge=1),
        isolated_logs=True,env=dict(CODEX_HOOK="0"),pins={k:sha(ROOT/k) for k in sources},
        gpu_after=["../../next22/device/lanes-complete.json#plan","==",PRIOR],gpu_idle_mib=512,
        deadline=None,history=HISTORICAL,layout=RUNS,policies=24,worlds=512,rollout=32,
        scope="Two balanced time blocks. All-coupled, short development timing. No transfer of historical gains or B3 claim.")


def partitions(name,first):
    workers,width=RUNS[name]
    return [[list(range(i,i+width)) for i in range(start,start+workers*width,width)]
            for start in range(first,first+24,workers*width)]


def idle():
    x=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True)
    check(not x.strip(),"foreign process")


def command(py,script,*args):
    return list(map(str,[py,"-B","-u",ROOT/"tools"/script,*args]))


def signature(path):
    import torch as t
    t.set_num_threads(1)
    def digest(x):
        h=hashlib.sha256()
        def add(z):
            if isinstance(z,t.Tensor):
                h.update(str((z.dtype,list(z.shape))).encode())
                h.update(z.contiguous().cpu().numpy().tobytes())
            elif isinstance(z,dict):
                for k in sorted(z,key=str):add(k);add(z[k])
            elif isinstance(z,(list,tuple)):
                for a in z:add(a)
            else:h.update(repr(z).encode()+b'|')
        add(x)
        return h.hexdigest()
    cp=t.load(path,map_location="cpu",weights_only=True)
    return {k:digest(cp[k])for k in ("actor","critic","logstd","aux","optimizer","rng","cuda_rng","episode_serial","previous_gyro")}


def go2(path,job,scripts):
    name,seed=job["name"],job["seed"]
    original=name in ("B0","B1","B1repeat","v3w12","v3w24")
    waves=partitions(name,seed)
    times=[]
    steady=[]
    launches=[]
    for number,parts in enumerate(waves):
        idle()
        jobs=[]
        for j,seeds in enumerate(parts):
            dest=path/f"wave{number}-p{j}"
            if original:args=command(scripts/"py40","rf_cross_v3.py",dest,BUDGET,*seeds)
            else:
                version="4.0.0" if name=="wide40" else "4.2.0"
                args=command(scripts/("py40" if version=="4.0.0"else "py42"),"rf_wide.py","train",dest,
                     "--arm","paired","--dt","1" if name=="step10"else ".2","--stack",version,
                     "--seeds",f"{seeds[0]}-{seeds[-1]}","--slots",24,"--updates",BUDGET,
                     "--first-save",BUDGET,"--save-every",BUDGET,*(["--allow-slow"]if version=="4.0.0"else []))
            jobs.append((dest,seeds,args))
        t0=time.perf_counter()
        children=[]
        try:
            for dest,seeds,args in jobs:
                with dest.with_suffix(".log").open("xb") as log:
                    children.append(subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT))
        finally:
            statuses=[p.wait()for p in children]
        times.append(time.perf_counter()-t0)
        check(all(z==0 for z in statuses),"training failed, original logs retained")
        launches.extend(jobs)
    # Post-run disk validation is timed separately. All training startup and checkpoint writes above are charged.
    result={}
    for dest,seeds,_ in launches:
        report=read(dest/"complete.json")
        blocks=[json.loads(l) for l in (dest/"blocks.jsonl").read_bytes().splitlines()]
        check(len(blocks)==BUDGET,"wrong update count")
        if original:
            check(sha(dest/"blocks.jsonl")==report["blocks_sha"] and report["method"]=="high" and report["seeds"]==seeds,"wrong B0/B1")
            check(all(x["physics_per_lane"]==x["update"]*512*32*100 for x in blocks),"substeps")
            elapsed=blocks[-1]["from_loop_s"]-blocks[0]["from_loop_s"]
        else:
            check(sha(dest/"blocks.jsonl")==report["blocks"] and report["updates"]==BUDGET,"wide clocks")
            elapsed=blocks[-1]["elapsed"]-blocks[0]["elapsed"]
        steady.append(elapsed)
        for s in seeds:
            k=str(s);start=read(dest/k/"start.json")
            first=dest/k/f"update-{BUDGET:06d}.pt"
            if original:
                rec=read(dest/k/"result.json")
                check(rec["training_complete"] and rec["optimizer_steps"]==32*BUDGET and
                      rec["policy_decisions"]==512*32*BUDGET and sha(first)==rec["checkpoint"]["sha256"],"work")
                final=rec["actor_hash"]
                rows=[json.loads(l)for l in (dest/k/"progress.jsonl").read_bytes().splitlines()]
                check(len(rows)==BUDGET,"truncated")
                fields=("mean_reward","speed_mae","abs_lateral","heading_mae","grad_norm","actor_delta",
                        "actor_loss","critic_loss","auxiliary_loss","counts","totals","physics_steps",
                        "optimizer_steps","policy_decisions","feedback_steps","curvature_rad2","bonus")
                trace=[hashlib.sha256(json.dumps([z[a]for a in fields],sort_keys=True).encode()).hexdigest()for z in rows]
            else:
                rec=report["learners"][k]
                check(rec["update"]==BUDGET and sha(first)==rec["checkpoint"]["sha256"],"wide final")
                final=rec["checkpoint"]["actor"]
                trace=[]
            result[k]=dict(initial=start["initial_sha256"],schedule=start["schedule_sha256"],
                           final=final,trace=trace,checkpoint=sha(first),state=signature(first) if original else {})
    check(len(result)==24,"all policies required")
    width=len(waves[0])
    seconds=sum(times)
    warm=sum(max(steady[i:i+width]) for i in range(0,len(steady),width))
    return dict(layout=name,wave_s=times,wall_s=seconds,decisions=24*512*32*BUDGET,states=result,
         decisions_s=24*512*32*BUDGET/seconds,worker_window_rate=24*512*32*(BUDGET-1)/warm,
         note="Worker window excludes first update and does not account for launch skew. Primary comparison uses inclusive wall.",
         verified=True)


def run(folder,key):
    base=folder.parent.parent
    scripts=base/"next22/bin"
    plan=read(folder/"plan.json")
    check(sha(base/"next22/device/plan.json")==PRIOR and read(base/"next22/device/lanes-complete.json")["plan"]==PRIOR,"handoff")
    job=plan["jobs"][key]
    name=job["name"]
    path=folder/"run"/key
    path.mkdir(parents=True)
    idle()
    stamp=time.time()
    if name in RUNS:
        data=go2(path,job,scripts)
    else:
        output=path/"measurement.json"
        if name=="contact":
            cmd=command(scripts/"py42","rf_cross_cuda.py",folder.parent,output,"--timed")
        else:
            cmd=command(scripts/"py42","rf_cross_pool.py","cuda",output,name,1877001+job["block"]*200,64,3)
        start=time.perf_counter()
        subprocess.run(cmd,cwd=ROOT,check=True)
        elapsed=time.perf_counter()-start
        row=read(output)
        if name=="contact":valid=row["passed"] and row["timed"] and bool(row["seconds"])
        else:
            valid=all(int(k)==0 for v in row["warnings"].values()for k in v)
        data=dict(layout=name,verified=valid,process_s=elapsed,wall_s=row.get("wall_s"))
    # The same 24 identities appear in every Go2 variant. Retain all compact learning and timing records.
    evidence={p.relative_to(folder.parent).as_posix():sha(p)for p in sorted(path.rglob("*"))
              if p.is_file() and p.name in ("blocks.jsonl","complete.json","measurement.json","progress.jsonl")}
    data.update(artifacts=evidence,started=stamp,end=time.time(),plan=sha(folder/"plan.json"))
    write(folder/"receipts"/(key+".json"),data)
    print(key,data["verified"],data.get("decisions_s"),flush=True)


def compare_states(a,b):
    check(a.keys()==b.keys() and len(a)==24,"different cohorts")
    out=[]
    for seed in sorted(a):
        x,y=a[seed],b[seed]
        diffs=[k for k in ("initial","schedule","final") if x[k]!=y[k]]
        first=next((i for i,(v,w) in enumerate(zip(x["trace"],y["trace"]),1) if v!=w),None)
        changed=[k for k in x["state"] if y["state"] and x["state"][k]!=y["state"][k]]
        if diffs or first or changed:out.append(dict(seed=seed,fields=diffs,first_log_diff=first,state=changed))
    return out


def report(folder):
    from tools.rf_cross_pool import compare
    plan=read(folder/"plan.json")
    while not (folder/"lanes-complete.json").exists():time.sleep(30)
    terminal=read(folder/"lanes-complete.json")
    check(terminal["plan"]==sha(folder/"plan.json"),"completion drift")
    results={}
    for i in (1,2):
        d={name:read(f)for name in RUNS if (f:=folder/"receipts"/f"u{i}-{name}.json").exists()}
        pairs={}
        if "B1" in d:
            r=d["B1"]
            for name,k in d.items():
                mismatches=compare_states(r["states"],k["states"])
                same=not mismatches and bool(next(iter(k["states"].values()))["trace"])
                pairs[name]=dict(measured_decisions_s=k["decisions_s"],mismatches=mismatches,
                     same_v3_trace=same,rate_over_B1=k["decisions_s"]/r["decisions_s"] if same else None)
        b0_ok="B0" in pairs and pairs["B0"]["same_v3_trace"]
        results[i]=dict(B1_over_B0=d["B1"]["decisions_s"]/d["B0"]["decisions_s"] if b0_ok else None,pairs=pairs)
        mix=[folder/"run"/f"u{i}-{k}"/"measurement.json"for k in CROSS]
        if all(f.exists()for f in mix):
            path=folder/f"mixed-{i}.json"
            compare(mix,path)
            results[i]["mixed"]=read(path)
    increments={}
    for k in ("v3w12","v3w24"):
        if not all(k in x["pairs"] and "B1repeat" in x["pairs"] and x["B1_over_B0"] is not None for x in results.values()):continue
        vals=[x["pairs"][k]["rate_over_B1"] for x in results.values()]
        repeats=[x["pairs"]["B1repeat"]["rate_over_B1"]for x in results.values()]
        if any(v is None for v in vals+repeats):continue
        increments[k]=dict(rate_ratios=vals,mean_growth_pct=100*(mean(vals)-1),
                           exceeds_repeat_spread=all(v>max(1,r) and v-1>abs(r-1)for v,r in zip(vals,repeats)))
    write(folder/"report.json",dict(plan=sha(folder/"plan.json"),states=terminal["states"],
        complete=all(v=="done"for v in terminal["states"].values()),blocks=results,increments=increments,
        B3_over_B1=None,scope="Raw short trials only. No mixed-stack multiplier or claim of qualified B3 throughput."))


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"isolation")
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("plan","run","report"));p.add_argument("folder",type=Path)
    p.add_argument("key",nargs="?")
    a=p.parse_args()
    if a.mode=="plan":
        f=a.folder/"plan.json"
        data=graph(a.folder)
        if f.exists():check(read(f)==json.loads(json.dumps(data)),"registered")
        else:write(f,data)
        print(sha(f),len(data["tasks"]))
    elif a.mode=="run":run(a.folder,a.key)
    else:report(a.folder)
