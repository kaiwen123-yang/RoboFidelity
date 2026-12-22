"""Two balanced blocks behind cross22. Diagnostic jobs never promote themselves to training."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from statistics import median
from collections import Counter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tools.rf_pool import check, read, sha, write

CROSS = "6bc96a2b8427ea937bfe074a1c5fdcfe9c0e5be81339cded7f9350ce9fe9f76f"
DEVICE = "f37e3479f1f46dd462863c76c9b7ffbc23f7b1c682cc95ea63572b7540e55efd"
MASK = "86117505da9b0470b2e29e822aa93ffebbe882548841f64660cb06f993395d85"
STATE = "6965b90f77910701372f10c7a2fee8e0d3dc0114e9b31b5655b204efbbce59b3"
LAYOUTS = ("repeat8", "native16", "tile8x2")
ROUTES = ("original", "indexed", "serial", "dual")
CODE = """tools/rf_route22.py tools/rf_tile22.py tools/rf_route_mix22.py tools/rf_width22.py tools/rf_wide.py
tools/rf_pool.py tools/rf_lanes.py tools/rf_cpu_lane.py robofidelity/next22.py
robofidelity/route22.cu robofidelity/go2_fast.cu robofidelity/go2_fast.h
robofidelity/go2_fast_fill.h scripts/p06/support.py scripts/p06/train.py scripts/p07/objectives.py
scripts/p07/gait.py scripts/p03/cmd_common.py scripts/p08/v3_solver_test.py""".split()


def jobs():
    items = []
    for arm, dt in (("e02", .2), ("e10", 1.)):
        for part in ("learn", "physics"):
            for layout in LAYOUTS:
                items.append((f"{arm}-{part}-{layout}",dict(part=part,dt=dt,layout=layout)))
    for n in (4096,16384,32768):
        for hi,lo in ((10,2),(2,1)):
            for mode in ROUTES:
                items.append((f"mix-{n}-{hi}-{lo}-{mode}",dict(part="mix",n=n,high=hi,low=lo,mode=mode)))
    # Reverse order within each series. Do not reorder policy identities.
    for block in (1,2):
        for group in (items[:12],items[12:]):
            for label,row in (group if block==1 else reversed(group)):
                yield f"r{block}-{label}",dict(block=block,**row)


def create(root):
    base = root.parent
    check(not (root/"plan.json").exists() and REPO==base/"repo", "new D54 directory required")
    src = base/"fuse20/run/s1-both/masks.bin"
    check(sha(src)==read(base/"fuse20/records/s1-both.json")["masks"]==MASK,"mask drift")
    dest = root/"inputs/s1-both.bin"
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        shutil.copyfile(src,dest)
    fixed = {"route22/inputs/s1-both.bin":MASK,"next22/a/step-cpu.npz":STATE,
             "next22/device/plan.json":DEVICE,"cross22/bench/plan.json":CROSS}
    for n in ("next22/bin/py42","route22/lib/route22.so"):
        fixed[n] = sha(base/n)
    check(root.name=="route22" and all(sha(base/k)==h for k,h in fixed.items()),"fixture drift")
    rows = dict(jobs())
    tasks = []
    for key, job in rows.items():
        tasks.append(dict(id=key, asks=key, stage=job["part"],lane="gpu",alone=True,tries=1,
                          done="receipts/"+key+".json",ok=[["exact","==",True]],
                          run=["{scripts}/py42","-B","-u","{repo}/tools/rf_route22.py","run","{root}",key]))
    plan = dict(schema="rf.lanes.v1",root=str(root),repo=str(REPO),names=dict(scripts=str(base/"next22/bin")),
                capacity=dict(gpu=1,cores=1,judge=1),tasks=tasks,jobs=rows,strict_edges=True,
                isolated_logs=True,env={"CODEX_HOOK":"0"},deadline=None,gpu_idle_mib=512,
                gpu_after=["../cross22/bench/lanes-complete.json#plan","==",CROSS],
                pins={n:sha(REPO/n) for n in CODE},inputs=fixed)
    write(root/"plan.json",plan)
    registration = {k:plan[k] for k in ("deadline","pins","inputs","jobs","gpu_after","gpu_idle_mib")}
    registration.update(plan=sha(root/"plan.json"),order=[x["id"]for x in tasks],
                        unit="Go2 numerical diagnostic and solver microbenchmark only",
                        common_seeds=list(range(978001,978009)),worlds_per_policy=512,
                        width_rollout=32,adam=32,high_per_policy=128,warmups=2,timed_repeats=6,
                        names=["stride","cluster","early","late"],primary_mask="late",
                        scope="No qualified speedup. Compare repeated timing blocks separately.")
    write(root/"registration.json",registration)


def handoff(root, plan):
    base = root.parent
    check(sha(root/"plan.json")==read(root/"registration.json")["plan"],"different registration")
    for name,h in plan["inputs"].items():
        check(sha(base/name)==h, "changed input "+name)
    for k,h in plan["pins"].items():
        check(sha(REPO/k)==h,"source drift "+k)
    for folder,expected in (("next22/device",DEVICE),("cross22/bench",CROSS)):
        end = read(base/folder/"lanes-complete.json")
        check(end["plan"]==expected, "handoff mismatch")
    busy=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True)
    check(not busy.strip(),"another GPU process active")


def run(root,key):
    plan=read(root/"plan.json")
    handoff(root,plan)
    receipt=root/"receipts"/(key+".json")
    check(not receipt.exists() and os.getenv("CODEX_HOOK")=="0" and __debug__,"job guard")
    job=plan["jobs"][key]
    start=time.time()
    import torch as t
    t.set_num_threads(1)
    check(t.cuda.is_available() and t.cuda.get_device_capability(0)==(12,0),"D54 device required")
    if job["part"]=="mix":
        from tools.rf_route_mix22 import run as measure
        row=measure(job,root)
    else:
        from tools.rf_width22 import gpu_run
        row=gpu_run(job,root/"work"/key/("capture-"+str(time.time_ns())))
        if "zero_partner_inputs" in row:
            row["active_exact"]=row["exact"]
            row["exact"]=row["active_exact"] and row["zero_partner_inputs"]["exact"]
        if job["part"]=="learn" and job["layout"]=="tile8x2":
            from tools.rf_tile22 import joined
            row["isolated_exact"]=row["exact"]
            row["joined"]=joined(job,root/"work"/key/("joined-"+str(time.time_ns())),root.parent)
            row["exact"]=row["exact"] and row["joined"]["exact"]
    row.update(id=key,job=job,plan=sha(root/"plan.json"),gpu=t.cuda.get_device_name(0),
               torch=str(t.__version__),started=start,elapsed_s=time.time()-start)
    write(receipt,row)
    print(key,row["exact"],flush=True)


def summarize(rows):
    groups={}
    for k,v in rows.items():
        job=v["job"]
        if job["part"]!="mix":
            groups.setdefault((job["dt"],job["part"]),[]).append(v)
    width={}
    for (dt,part),members in groups.items():
        same_input=len({tuple(v["input_sha"]) for v in members})==1
        same_ref=len({v["reference"] for v in members})==1
        width[f"{dt}-{part}"]=dict(input_agrees=same_input,reference_agrees=same_ref,
            comparable=len(members)==6 and same_input and same_ref,
            layouts={v["id"]:dict(exact=v["exact"],first=v["first"],
                zero_first=v.get("zero_partner_inputs",{}).get("first"),
                isolated_exact=v.get("isolated_exact",v.get("active_exact",v["exact"])),
                joined={k:x for k,x in v.get("joined",{}).items() if k!="trace"}) for v in members})
    mixed={}
    for n in (4096,16384,32768):
        for h,l in ((10,2),(2,1)):
            for mode in ROUTES[1:]:
                for name in ("stride","cluster","early","late"):
                    tag=f"mix-{n}-{h}-{l}-"
                    refs=[rows.get(f"r{i}-{tag}original") for i in (1,2)]
                    trials=[rows.get(f"r{i}-{tag}{mode}") for i in (1,2)]
                    if not all(r and r["exact"] for r in refs+trials):
                        continue
                    sub=[r["rows"][name] for r in refs+trials]
                    if any(s["near_plane"] for s in sub) or len({(s["mask"],tuple(s["output"]))for s in sub})!=1:
                        continue
                    savings=[v["saving"] for v in sub[2:]]
                    high_times=[median(z[0] for z in r["uniform"][str(h)]) for r in refs]
                    low_times=[median(z[0] for z in r["uniform"][str(l)]) for r in refs]
                    costs=[s["wall_median_ms"][mode] for s in sub[2:]]
                    mixed[tag+mode+"-"+name]=dict(vs_original=savings,both_positive=min(savings)>0,
                        vs_all_high=[1-a/b for a,b in zip(costs,high_times)],
                        vs_all_low=[1-a/b for a,b in zip(costs,low_times)])
    return dict(width=width,mixed=mixed,B3_over_B1=None,B3_over_B2=None,
                scope="Pair only within identical requests. Positive microtiming is not a training gain.")


def report(root):
    while not (root/"lanes-complete.json").exists():
        time.sleep(20)
    end=read(root/"lanes-complete.json")
    h=sha(root/"plan.json")
    check(h==end["plan"]==read(root/"registration.json")["plan"],"plan mismatch")
    rows={}
    hashes={}
    for k,job in jobs():
        if end["states"][k] not in ("done","negative"):
            continue
        f=root/"receipts"/(k+".json")
        r=read(f)
        check(r["id"]==k and r["job"]==job and r["plan"]==h and
              r["exact"]==(end["states"][k]=="done"), "bad receipt "+k)
        rows[k]=r
        hashes[k]=sha(f)
    write(root/"report.json",dict(plan=h,states=end["states"],counts=dict(Counter(end["states"].values())),
                                  receipts=hashes,coverage_complete=len(rows)==72,**summarize(rows)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op",choices=("create","run","report"))
    parser.add_argument("root",type=Path)
    parser.add_argument("key",nargs="?")
    args=parser.parse_args()
    root=args.root.resolve()
    check(__debug__ and os.getenv("CODEX_HOOK")=="0","isolation")
    if args.op=="run":
        run(root,args.key)
    elif args.op=="report":
        report(root)
    else:
        create(root)
