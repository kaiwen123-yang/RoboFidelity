"""Registered hybrid CUDA and reproducible-learning jobs. Load CUDA only inside a GPU worker."""
from tools.rf_pool import read, check, sha
from tools.rf_route22 import STATE, MASK

WIDTHS=(4096,8192,12288,16384,24576,32768)
REQUESTS=((10,2),(10,5),(2,1))
STEPS=(.2,.4,1.,2.)


def jobs(root):
    check(sha(root.parent/"next22/a/step-cpu.npz")==STATE and
          sha(root.parent/"route22/inputs/s1-both.bin")==MASK,"frozen state and mask")
    jobs={"build":dict(cpu=True,kind="build",arch="sm_120")}
    for b in (1,2):
        order=lambda v: list(v) if b==1 else list(v)[::-1]
        seeds=list(range(2620001+(b-1)*32,2620027+(b-1)*32))
        for dt in order((.2,1.)):
            for n in order((16,24)):
                jobs[f"a{b}-{round(dt*10)}-{n}"]=dict(kind="adjoint",block=b,dt=dt,seeds=seeds[:n])
        for w,req in order([(w,p) for w in WIDTHS for p in REQUESTS]):
            jobs[f"h{b}-{w}-{req[0]}-{req[1]}"]=dict(kind="hybrid",block=b,worlds=w,high=req[0],low=req[1],
                                                         needs=["build"])
        for dt in order(STEPS):
            pair=[]
            stem=f"g{b}-{round(dt*10)}"
            for m in order(("eager","graph")):
                key=stem+"-"+m
                jobs[key]=dict(kind="training",block=b,dt=dt,seeds=seeds[:24],method=m,updates=12)
                pair.append(key)
            jobs[stem+"-compare"]=dict(kind="compare",cpu=True,block=b,dt=dt,needs=pair)
        for dt in order((.2,1.)):
            for m in order(("eager","graph")):
                jobs[f"m{b}-{round(dt*10)}-{m}"]=dict(kind="migration",method=m,dt=dt,block=b,seeds=seeds)
    return jobs


def paired(root,job):
    from tools.rf_graph26 import mismatch
    a,b=sorted([read(root/"receipts"/(k+".json")) for k in job["needs"]],key=lambda r:r["job"]["method"])
    check(a["job"]["method"]=="eager" and b["job"]["method"]=="graph" and
          a["job"]["seeds"]==b["job"]["seeds"] and a["job"]["dt"]==b["job"]["dt"]==job["dt"] and
          a["work"]==b["work"]==24*512*32*12,"invalid comparison")
    diff=mismatch(a["trace"],b["trace"])
    good=diff["first"] is None
    return dict(eligible=good,comparison=diff,work=a["work"],
                wall_s=[r["seconds"] for r in (a,b)],warning_actions=[r["warning_actions"] for r in (a,b)],
                clock="worker measurement after python entry, includes imports of GPU code, init, training and hashing",
                wall_ratio=a["seconds"]/b["seconds"] if good else None,
                learn_ratio=a["steady_medians"]["learn_s"]/b["steady_medians"]["learn_s"] if good else None)


def measure(root,folder,job):
    from tools import rf_hybrid26,rf_graph26
    kind=job["kind"]
    if kind=="build":
        return rf_hybrid26.build(root,folder,job["arch"])
    if kind=="hybrid":
        return rf_hybrid26.run(root,job)
    if kind=="compare":
        return paired(root,job)
    return dict(adjoint=rf_graph26.adjoint,training=rf_graph26.training,
                migration=rf_graph26.migration)[kind](folder,job)
