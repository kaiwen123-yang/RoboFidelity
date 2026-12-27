"""Compare protected, hybrid and ordinary solvers on the very same pre-action states and requests."""
from pathlib import Path
import hashlib
import statistics
import time
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from robofidelity import twin27 as twin
from tools import rf_relay26 as training, rf_route27 as route
from tools.rf_pool import read,write,check,sha
from tools.rf_reconcile26 import signature

UPSTREAM="c8d7c53cede313f605f162dab18df4131fdbceaebe69020d29b08a48c6daf533"
PARENT="bb5a03a9b312cb7b38a1d2eef716d4bf13ca5ced6149a6c2b5684afb754a651c"
MEMBERS="08fed9e13cf83060d9403761f90ccc831f4d5b56ba63eea6563ed109962f15ec"
KERNEL="c21a80729ac0808ba409e4c0b77234d4fc3b7bfd475953cf1742781548f0f72d"
WIDTHS=(8,16,24)
TEACHERS={"exchange":"small","noA":"general"}
TICKS=12
GRID=(0,1,63,64,65,127,128,129,255,256,257,511,512,513,1024)
NEW=("two","narrow","fine","coarse")


def source(root):
    old=root.parent/"resume27"
    check(sha(root.parent/"prefix27/plan.json")==UPSTREAM and sha(old/"plan.json")==PARENT,"block")
    z=read(old/"upload/verified.json")
    f=old/"upload/members.json"
    check(z["plan"]==PARENT and z["members"]==sha(f)==MEMBERS and z["id"]==951667577,"publication")
    listing=read(f)
    evidence={k:listing["receipts/"+k+".json"]["sha256"] for k in
              ("d1-exchange","d1-noA","fit-10","route-10","compile")}
    for k,h in evidence.items():
        path=old/"receipts"/(k+".json")
        row=read(path)
        check(sha(path)==h and row["id"]==k and row["plan"]==PARENT and row["eligible"],"bound source")
        if k.startswith("d1-"):
            check(row["trace"]==sha(old/f"runs/{k}/trace.json") and row["job"]["seeds"]==list(training.IDS),
                  "trajectory binding")
    check(sha(old/"runs/compile/guarded.so")==KERNEL and read(old/"receipts/compile.json")["binary"]==KERNEL,
          "reused checked kernel")
    check(read(old/"receipts/route-10.json")["selected"]=="overlap","original route")
    check(training.frozen_fit(old,10)[1]==read(old/"receipts/fit-10.json")["fit"],"predictor")
    for s,h in read(old/"receipts/d1-exchange.json")["job"]["parents"].items():
        check(sha(training.checkpoint(old,int(s)))==h, "448 checkpoint")
    return old,evidence


def design(evidence):
    d={"source":dict(kind="source",cpu=True,bindings=evidence)}
    for mode in ("small",*NEW):
        d["check-"+mode]=dict(kind="check",mode=mode,needs=["source"],policies=16)
    pre=list(d)
    cases=[(w,a) for w in WIDTHS for a in TEACHERS]
    for block in (1,2):
        for width,teacher in (cases if block==1 else cases[::-1]):
            d[f"pair-{block}-{width}-{teacher}"]=dict(kind="pair",teacher=teacher,width=width,
                block=block,updates=TICKS,after=pre,needs=["source","check-small"])
    d["report"]=dict(kind="report",cpu=True,after=list(d))
    return d


def jobs(root):
    return design(source(root)[1])


def build(old,folder,width):
    import torch as t
    t.set_num_threads(1)
    ids=list(training.IDS[:width])
    req=read(old/"receipts/d1-exchange.json")["job"]
    use=dict(req,backend="overlap")
    raw=dict(read(old/"receipts/d1-noA.json")["job"],backend="general")
    a=route.construct(old,folder/"protected",use,ids,"strict-two")
    b=route.construct(old,folder/"ordinary",raw,ids,"general")
    check(a.n==b.n==width*512 and a.sim.n==b.sim.n==a.n,"full capacity")
    check(a.sim.setting=="strict" and a.sim.route=="low_first" and b.sim.backend=="general","backend")
    twin.provision(a)
    return a,b


def clock():
    import torch as t
    t.cuda.synchronize()
    return time.perf_counter()


def verify(root,folder,job):
    import torch as t
    old,evidence=source(root)
    a,b=build(old,folder,job["policies"])
    s=a.sim
    who=t.arange(s.n,device=a.device)
    s.sub.copy_(t.where(who%4==0,10,2).int())
    s.pre=s.sub.clone()
    frame=twin.capture(s,t.zeros(s.n,12,device=a.device),a.plan[:,6],a.plan[:,5])
    mode=job["mode"]
    def execute(label,force=()):
        return twin.execute(label,s,b.sim,frame,clock,force)[0]
    baseline=execute("general")
    hits=[]
    first=None
    for count in GRID:
        for sub in ((twin.HALF[mode],) if mode in twin.HALF else (10,2)):
            ids=(frame["sub"]==sub).nonzero().flatten()[:count]
            force=ids.tolist()
            check(len(force)==count,"forced roster")
            reference=execute("small",force)
            y=execute(mode,force)
            if mode in twin.HALF:
                expected=twin.splice(reference,baseline,frame["sub"],mode)
            else:
                expected=reference
            current=twin.mismatch(expected,y)
            # For forced rows even the protected route must execute the identical ordinary solve.
            if count and current is None:
                for field in twin.FIELDS:
                    if field=="flags":
                        continue
                    axis=1 if field in twin.SENSORS else 0
                    z,w=(v[field].index_select(axis,ids).contiguous().view(t.uint8) for v in (y,baseline))
                    if not t.equal(z,w):
                        current=dict(field=field,reason="forced result differs from full ordinary engine")
                        break
            if current and first is None:
                first=dict(precision=sub,forced=count,**current)
            hits.append(dict(tier=sub,forced=count,output=twin.signature(y),expected=twin.signature(expected)))
    return dict(eligible=first is None,first=first,cases=hits,mode=mode,frame=twin.signature(frame),binary=KERNEL)


def collect(old,p,teacher,updates):
    """Only the matched teacher generates actions. Store pre-action tensors and the observed outcome."""
    import torch as t
    key="d1-"+teacher
    frozen=read(old/f"runs/{key}/trace.json")["trajectory"]
    trace={str(slot["seed"]):[] for slot in p.slot}
    expect={s:frozen[s][:updates] for s in trace}
    tape=[]
    original=p.sim.step
    def record(action,bias,down):
        x=twin.capture(p.sim,action,bias,down)
        result=original(action,bias,down)
        tape.append((x,twin.outcome(p.sim)))
        return result
    start=clock()
    p.sim.step=record
    phases=dict(rollout_s=0.,learn_s=0.,audit_s=0.)
    try:
        for j in range(updates):
            training.step(p,trace,[],phases)
            check(len(tape)==32*(j+1),"recorded steps")
    finally:
        p.sim.step=original
    elapsed=clock()-start
    return tape,dict(trajectory=signature(trace),expected=signature(expect),seconds_with_instrumentation=elapsed,
                     first=training.mismatch(expect,trace),frames=len(tape),
                     allocated_peak_bytes=t.cuda.max_memory_allocated())


def summarize(items):
    check(bool(items),"missing times")
    result={k:sum(z[k] for z in items) for k in items[0] if k!="elapsed"}
    times=[z["elapsed"] for z in items]
    check(all(t>0 for t in times),"duration")
    return dict(**result,count=len(items),total_s=sum(times),median_s=statistics.median(times),
                p95_s=sorted(times)[(95*len(times)+99)//100-1])


def paired(root,folder,job):
    import torch as t
    old,evidence=source(root)
    modes=[k for k in twin.MODES if k=="general" or read(root/f"state/check-{k}.json")["state"]=="done"]
    for k in modes:
        if k!="general":
            r=read(root/f"receipts/check-{k}.json")
            check(r["id"]=="check-"+k and r["plan"]==sha(root/"plan.json") and r["eligible"],"guard")
    check({"small","general"}<=set(modes),"reference paths")
    teacher=job["teacher"]
    start=clock()
    a,b=build(old,folder,job["width"])
    built=clock()-start
    s,g=a.sim,b.sim
    s.profile="small"
    tape,record=collect(old,a if teacher=="exchange" else b,teacher,job["updates"])
    print("recorded",len(tape),record["first"],flush=True)
    check(all(k in s.resources for k in (10,2)), "two precisions")
    sample=tape[0][0]
    for name in modes:
        twin.execute(name,s,g,sample,clock)
    first={}
    rows=[]
    fingerprints={m:hashlib.sha256() for m in modes}
    inputs=hashlib.sha256()
    for tick,(x,truth) in enumerate(tape):
        order=twin.cycle(modes,tick,job["block"]==2)
        digest=twin.signature(x)
        inputs.update(digest.encode())
        result,times={},{}
        for label in order:
            result[label],times[label]=twin.execute(label,s,g,x,clock)
        check(twin.signature(x)==digest,"input overwritten")
        reference=result["small"]
        official=result["general"]
        for label,y in result.items():
            fingerprints[label].update(twin.signature(y).encode())
            target=(twin.splice(reference,official,x["sub"],label) if label in twin.HALF
                    else official if label=="general" else reference)
            bad=twin.mismatch(target,y)
            if bad and label not in first:
                first[label]=dict(tick=tick,**bad)
        diff=twin.mismatch(truth,result[TEACHERS[teacher]])
        if diff and "carrier" not in first:
            first["carrier"]=dict(tick=tick,**diff)
        def maxima(k):
            return float((reference[k]-official[k]).abs().max().item())
        gap=dict(qpos=maxima("q"),qvel=maxima("v"),force=maxima("trace"))
        rows.append(dict(tick=tick,order=order,times=times,gap=gap))
        if (tick+1)%64==0:
            print(tick+1,sorted(first),flush=True)
    path=folder/"readout.json"
    write(path,dict(rows=rows,modes=modes))
    ok=record["first"] is None and not ({"carrier","small","general"} & first.keys())
    totals={m:summarize([r["times"][m] for r in rows]) for m in modes}
    return dict(eligible=ok,readout=sha(path),initialization_s=built,recording=record,methods=modes,
                input_sha256=inputs.hexdigest(),outputs={m:h.hexdigest() for m,h in fingerprints.items()},
                first=first,totals=totals,matched={k:ok and k not in first for k in modes},kernel=KERNEL,
                peak_torch_bytes=t.cuda.max_memory_allocated(),decisions=len(tape)*s.n,
                gap_max={k:max(z["gap"][k] for z in rows) for k in rows[0]["gap"]})
def compare(rows):
    tables={}
    speed=[]
    all_methods=set(twin.MODES)
    for width in WIDTHS:
        for teacher in TEACHERS:
            name=f"{width}-{teacher}"
            both=[rows.get(f"pair-{i}-{name}") for i in (1,2)]
            if not all(r and r["eligible"] for r in both):
                tables[name]=dict(available=False)
                all_methods.clear()
                continue
            x,y=both
            aligned=x["input_sha256"]==y["input_sha256"] and x["methods"]==y["methods"]
            keys=[m for m in x["methods"] if aligned and x["matched"][m] and y["matched"][m] and
                  x["outputs"][m]==y["outputs"][m]]
            avail=all(k in keys for k in ("small","general"))
            all_methods.intersection_update(keys)
            times={k:[r["totals"][k]["total_s"] for r in both] for k in keys}
            tables[name]=dict(available=avail,inputs_match=aligned,seconds=times,matched=keys)
            if avail:
                for ref in ("small","general"):
                    tables[name]["relative_to_"+ref]={k:[t/b for t,b in zip(times[k],times[ref])] for k in keys}
                speed.append(times)
    complete=len(speed)==len(WIDTHS)*len(TEACHERS)
    # A contender must beat both direct controls in each order and on both teachers at all widths.
    advance=[m for m in NEW if complete and m in all_methods and all(
        z[m][i]<.97*min(z["small"][i],z["general"][i]) for z in speed for i in (0,1))]
    return dict(eligible=bool(advance),complete=complete,consider=advance,breakdown=tables,
                scope="Matched single-step diagnostic only. Hybrid numerical paths require a new independent control test.")


def measure(root,folder,job):
    if job["kind"]=="source":
        old,checked=source(root)
        check(checked==job["bindings"],"bound data")
        return dict(eligible=True,inputs=checked,trajectory_source=PARENT,binary=KERNEL)
    if job["kind"]=="report":
        states={k:read(root/f"state/{k}.json")["state"] for k in job["after"]}
        items={}
        for k,state in states.items():
            if not k.startswith("pair-") or state not in ("done","negative"):
                continue
            r=read(root/f"receipts/{k}.json")
            check(r["id"]==k and r["plan"]==sha(root/"plan.json") and
                  sha(root/"runs"/k/"readout.json")==r["readout"],"signed comparison")
            items[k]=r
        table=compare(items)
        write(folder/"comparison.json",dict(**table,states=states))
        return dict(**table,states=states)
    with twin.profiles():
        if job["kind"]=="check":
            return verify(root,folder,job)
        check(job["kind"]=="pair","action")
        return paired(root,folder,job)
