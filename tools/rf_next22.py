"""Development queue only. The dispatcher never launches legacy or 512+ update training."""
import argparse
import json
import os
from pathlib import Path
import sys
import zipfile
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from tools.rf_pool import sha as digest, read as load, check, write as save
from robofidelity import next22 as reg

# Only the previously measured, release-verified pairs are admissible.
ARCHIVES={"f1-fine":"9f45091e0ae27be2b560e8a2a8788566f2f9342d8a02b10d4f3886cf595a7322",
          "f2-fine":"fdc312f1229b45372ab2be8e332d34bf070bba9203f077413079515587e23877"}


def fetch(a):
    """Checkpoints 64, 128, 256, 384, 512 of f1-fine and f2-fine with their verdicts, from disk or from the published archive."""
    root = a.root
    check(not (root/"cpu.json").exists(),"inputs already in use")
    old = root.parent/"joint20"
    dest = root/"r2/ck"
    index = {}
    for name, seeds in reg.OLD.items():
        want = {f"run/{name}/{s}/update-{u:06d}.pt": dest/name/str(s)/f"update-{u:06d}.pt" for s in seeds for u in reg.MATCH}
        want |= {f"scores/{name}-{u}.json": dest/f"{name}-{u}.json" for u in reg.MATCH}
        missing = {k: p for k, p in want.items() if not p.exists()}
        archive = None
        for k, p in missing.items():
            p.parent.mkdir(parents=True, exist_ok=True)
            data = None
            if (old/k).is_file():
                data = (old/k).read_bytes()
            else:
                if archive is None:
                    f = next((x for x in (old/"upload"/(name+".zip"), root/"r2"/(name+".zip")) if x.exists()), None)
                    check(f is not None and digest(f)==ARCHIVES[name],"provide the verified joint20 archive")
                    archive = zipfile.ZipFile(f)
                data = archive.read(k)
            tmp = p.with_name(p.name+".partial")
            tmp.write_bytes(data)
            tmp.replace(p)
        # The archive's own record of the checkpoint digests is inside every verdict.
        for u in reg.MATCH:
            for r in load(dest/f"{name}-{u}.json")["rows"]:
                check(digest(dest/name/str(r["seed"])/f"update-{u:06d}.pt") == r["checkpoint"], f"{name} {r['seed']} {u} is not the judged file")
        index[name] = {k: digest(p) for k, p in sorted(want.items())}
    # The same actors in the layout of the new trainer, for the loader test.
    import torch as t
    for s in reg.OLD["f1-fine"]:
        cp = t.load(dest/"f1-fine"/str(s)/"update-000512.pt", map_location="cpu", weights_only=True)
        p = root/"r0/bridge"/str(s)
        p.mkdir(parents=True, exist_ok=True)
        init = cp.get("initial_sha256", "bridge")
        cp.update(initial_sha256=init, protocol=dict(project="RoboFidelity-wide-v1", method="bridge", feedback_ms=2, decision_ms=20, training_worlds=512))
        t.save(cp, p/"update-000512.pt")
        save(p/"start.json", dict(arm="bridge", initial_sha256=init))
    save(dest/"index.json", index)


def bootstrap(root):
    # Preserve the independent 4.0.0 and 4.2.0 directories on this host.
    base=root.parent
    for suffix in ("40","42"):
        wrapper=root/"bin"/("py"+suffix)
        wrapper.parent.mkdir(parents=True,exist_ok=True)
        text=("#!/bin/bash\nset -eu\nexport RF="+str(base)+"\n"
              "export PATH=/root/miniconda3/bin:/usr/local/cuda/bin:$PATH\n"
              "export CODEX_HOOK=0 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1\n"
              f"export PYTHONPATH={base}/env{suffix}:{base}/common:{base}/repo/scripts:{base}/repo:{base}/repo/tools\n"
              f"export RF_FIXTURE_ROOT={base}/repo/assets/go2 WARP_CACHE_PATH={root}/cache{suffix} PROBE_POLICY=coupled MUJOCO_GL=egl\n"
              'exec /root/miniconda3/bin/python "$@"\n')
        if wrapper.exists():check(wrapper.read_text()==text,"interpreter changed")
        else:
            wrapper.write_text(text)
            wrapper.chmod(0o700)


def bridge(root):
    p=root/"probe"
    reference=root/"r2/ck/f1-fine-512.json"
    raw=p/"judge-rows.json"
    scored=load(p/"judge.json")
    check(digest(raw)==scored["raw"] and scored["judge"]==digest(REPO/"tools/rf_six_evaluate.py"),"frozen judge")
    check(scored["policies"]==8 and scored["physics_ms"]==.2 and scored["mjwarp"]=="4.0.0","coverage")
    result=reg.verify_bridge(load(reference)["rows"],load(raw)["rows"])
    result.update(reference=digest(reference),measured=digest(raw),judge=scored["judge"])
    for k in ("state02","state10"):
        z=load(p/k/"audit.json")
        result[k]=z["passed"] and all(v==z["states"]["first"] for v in z["states"].values())
    result["learner"]=load(p/"contact.json")["passed"]
    result["private"]=load(p/"private.json")["passed"]
    result["passed"]=result["passed"] and result["state02"] and result["state10"] and result["learner"]
    result["scope"]="Shared-card correctness only. No speed or acceptance claim."
    return result


def graph(root):
    device=root/"device"
    owner="{repo}/tools/rf_pool.py"
    tasks=[]
    jobs={}
    def add(k,stage,kind,args,evidence,needs=(),py="py42",exe="rf_wide.py",hold=None,**fields):
        jobs[k]=dict(kind=kind,args=list(map(str,args)),python=py,exe=exe,evidence=evidence,**fields)
        row=dict(id=k,asks=k,lane="judge" if kind=="judge" else "gpu",alone=True,stage=stage,tries=1,
                 needs=list(needs),done="receipts/"+k+".json",ok=[["passed","==",True]],
                 run=["{W}/bin/py40","-B","-u",owner,"{root}",k])
        if hold:row["hold"]=hold
        tasks.append(row)
    def trial(k,stage,arm,width,first,n,needs,version="4.2.0",extra=(),count=None,kind="train",**other):
        check(0<n<=reg.STEPS and not reg.LONG,"long queue is parked")
        dest=stage.lower()+"/"+k
        seeds=list(range(first,first+(count or width)))
        params=["train","{D}/"+dest,"--arm",arm,"--slots",width,"--seeds",f"{seeds[0]}-{seeds[-1]}",
                "--updates",n,"--first-save",min(64,n),"--save-every",min(64,n),"--stack",version,
                *reg.args(arm),*extra]
        if version=="4.0.0":params.append("--allow-slow")
        add(k,stage,kind,params,dest+"/complete.json",needs,py="py40" if version=="4.0.0" else "py42",
            width=width,seeds=seeds,updates=n,output=dest,version=version,arm=arm,**other)
    add("contact","R0","check",["{D}/r0/contact.json","--device","cuda"],"r0/contact.json",exe="rf_wide_check.py")
    add("private","A","check",["gpu","{D}/a/mixed.json","--lib","{W}/lib","--states","{W}/a/step-cpu.npz",
        "--nvcc","/usr/local/cuda/bin/nvcc"],"a/mixed.json",exe="rf_fast_check.py")
    controls=[]
    for arm in ("e10","e02"):
        k="ident-"+arm
        add(k,"R0","audit",["audit","{D}/r0/"+k,"--arm",arm,"--slots",8,"--seeds","979101-979116",
            "--updates",4,"--first-save",4,"--save-every",4,*reg.args(arm)],"r0/"+k+"/audit.json",["contact"])
        controls.append(k)
    trial("isolated","V3","e10",8,979401,4,controls,extra=["--audit-state"])
    trial("refill","V3","e10",8,979393,4,["isolated"],extra=["--audit-state"],count=16,kind="refill",
          baseline="v3/isolated")
    # Same inputs in reverse physical order. No switching stacks inside a process.
    pairs=[("e02",8,"4.0.0"),("e02",8,"4.2.0"),("e10",8,"4.0.0"),("e10",8,"4.2.0")]
    pairs+=[(a,w,"4.2.0") for w in (16,32,64) for a in ("e02","e10")]
    pairs+=[("e10",128,"4.2.0")]+[(a,16,"4.2.0") for a in ("e04","e05","e20")]
    for turn in (1,2):
        for a,w,ver in (pairs if turn==1 else pairs[::-1]):
            k=f"bench{turn}-{a}-{w}-"+ver.replace(".","")
            trial(k,"R0",a,w,978001,12,controls,version=ver)
    # An incomplete or noisy control blocks inference, not unrelated diagnostic measurements.
    common=[*controls,"bench1-e02-8-420","bench2-e02-8-420","bench1-e10-8-420","bench2-e10-8-420"]
    train=[]
    for block in (1,2):
        first=970001+(block-1)*8
        for arm in (reg.ORDER if block==1 else reg.ORDER[::-1]):
            k=f"b{block}-{arm}"
            trial(k,"R1",arm,8,first,reg.STEPS,common)
            train.append(k)
    # Score all registered checkpoints. No cheap screen, cherry-picking or early exit.
    for k in train:
        job=jobs[k]
        for u in reg.POINTS:
            key=f"judge-{k}-{u}"
            dest="verdict/"+key+".json"
            add(key,"E12","judge",["{D}/"+job["output"],"{D}/"+dest,"--pairs",*[f"{s}:{u}"for s in job["seeds"]]],
                dest,[k],py="py40",exe="rf_wide_eval.py",hold=["../gates/r2.json#frozen","==",True],
                at=u,seeds=job["seeds"],model=job["output"])
    sources="tools/rf_next22.py tools/rf_pool.py tools/rf_lanes.py tools/rf_bias_report22.py tools/rf_wide.py tools/rf_wide_check.py tools/rf_wide_eval.py tools/rf_six_evaluate.py tools/rf_fast_check.py robofidelity/next22.py robofidelity/go2_fast.cu robofidelity/go2_fast.cpp robofidelity/go2_fast.h robofidelity/go2_fast_fill.h robofidelity/go2_fast.py scripts/p06/support.py scripts/p07/objectives.py scripts/p06/train.py scripts/p07/gait.py scripts/p03/cmd_common.py scripts/p08/v3_solver_test.py".split()
    return dict(schema="rf.lanes.v1",repo=str(REPO),root=str(device),names={"W":str(root)},isolated_logs=True,strict_edges=True,
         tasks=tasks,jobs=jobs,env=dict(CODEX_HOOK="0",PYTHONDONTWRITEBYTECODE="1"),capacity=dict(cores=1,gpu=1,judge=1),
         min_free_gib=48,gpu_idle_mib=1500,gpu_after=["../handoff/ready.json#ready","==",True],
         deadline=None,long=False,pins={k:digest(REPO/k)for k in sources},
         decision="Development screen only. All 512 and 1024 update runs remain unregistered and paused. No promotion.")


def build(root):
    bootstrap(root)
    r=bridge(root)
    check(r["passed"],"unverified bridge")
    p=graph(root)
    p["bridge"]=r
    p["wrappers"]={f.name:digest(f)for f in (root/"bin").glob("py4?")}
    p["cpu"]=digest(root/"cpu.json")
    for dest,doc in [(root/"gates/bridge.json",r),(root/"device/plan.json",p)]:
        if dest.exists():check(load(dest)==doc,"plan already frozen")
        else:save(dest,doc)
    print(len(p["jobs"]),digest(root/"device/plan.json"),r,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("build","fetch"))
    parser.add_argument("root",type=Path)
    a=parser.parse_args()
    check(os.getenv("CODEX_HOOK")=="0" and __debug__,"independent CPU process")
    if a.mode=="build":build(a.root)
    else:fetch(a)
