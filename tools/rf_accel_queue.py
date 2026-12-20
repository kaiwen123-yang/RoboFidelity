"""Work-limited execution comparisons, no deadline. All schedules keep private IDs."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_world_state import check,load,save,digest

SMOKE=("sm-serial","sm-shared","sm-fused")
FILES=("tools/rf_accel_world.py","tools/rf_accel_train.py","tools/rf_accel_fit.py",
       "tools/rf_accel_queue.py","tools/rf_accel_slots.py","tools/rf_accel_probe.py",
       "tools/rf_accel_kernel.py","robofidelity/accel_solver.py","tools/rf_behavior_train.py",
       "tools/rf_behavior_gpu.py","robofidelity/rf_train.py","robofidelity/behavior.py",
       "tools/rf_behavior_audit.py","scripts/p08/v3_fusion.py")
EVIDENCE=("model","held","price","price-raw","mixed512","mixed4096","kernels-4096","slots-1")
METHODS=("serial","shared","fused","dense","dense-fused","random","event","gain","probability")


def matrix():
    out={}
    def add(prefix,kind,seeds,updates):
        arm={"random":"L_random","event":"L_event","gain":"L_gain","probability":"L_probability",
             "dense":"high","dense-fused":"high"}.get(kind,"L_ratio")
        layout="dense" if arm=="high" else "serial" if kind=="serial" else "shared"
        kernel="jt18" if kind in ("fused","dense-fused") else "fixed"
        out[prefix+"-"+kind]=dict(arm=arm,layout=layout,kernel=kernel,updates=updates,seeds=list(seeds),
                                  rearrange=kind=="move")
    for kind in ("shared","move","solo","serial","fused"):
        add("layout",kind,range(976101,976102 if kind=="solo" else 976109),4)
    for i in range(2):
        for kind in (METHODS if i==0 else METHODS[::-1]):
            add("test"+str(i+1),kind,range(977001+i*8,977009+i*8),24)
    return out


def plan(root):
    data=root/"results"
    spec=matrix()
    return dict(schema="rf.accel.queue.1",order=list(spec),matrix=spec,smoke=list(SMOKE),
                files={k:digest(ROOT/k) for k in FILES},evidence={k:digest(data/(k+".json")) for k in EVIDENCE},
                features=digest(root.parent/"behave18/models/local.json"),
                objective="time_to_qualified_policy",scope="execution screen only; shared card, no E12 claim",
                stage1="5 layout trials immediately after exact smoke",
                stage2="2 x 9 PPO trials after layout checks and successful joint20 GPU closeout",
                reference="serial identical masks; full high separately; no claim against fastest qualified",
                deadline=None)


def bind(path,value):
    if not path.exists():
        save(path,value)
    check(load(path)==json.loads(json.dumps(value)),"registration changed: "+path.name)


def compare(root,ref,name):
    from tools import rf_behavior_audit as a
    import numpy as np
    import torch as t
    t.set_num_threads(1)
    packets=[load(root/"results"/(n+".json")) for n in (ref,name)]
    dirs=[root/"run"/n for n in (ref,name)]
    spec=packets[1]["spec"]
    u,seeds=spec["updates"],spec["seeds"]
    left=packets[0]["spec"]
    check(left["arm"]==spec["arm"] and u==left["updates"],"different decision method")
    for z,d in zip(packets,dirs):
        check(z["proof"]==digest(d/"complete.json") and z["masks"]==digest(d/"masks.bin")
              and all(digest(d/k)==v for k,v in z["snapshots"].items()),"receipt drift")
    try:
        masks=[np.fromfile(d/"masks.bin",dtype="u1").reshape(u,32,-1,64) for d in dirs]
        check(np.array_equal(masks[0][:,:,[left["seeds"].index(s) for s in seeds]],masks[1]),"world masks")
        logs=a.compare(*dirs,u,seeds)
        check(logs["weights"],"weights missing")
        for s in map(str,seeds):
            for step in (1,u):
                x,y=[a.checkpoint(d/s,step) for d in dirs]
                for k in a.KEYS:
                    check(a.equal(x[k],y[k]),f"{s} checkpoint {step} {k}")
        return dict(exact=True,keys=a.KEYS,logs=logs)
    except (AssertionError,ValueError) as error:
        return dict(exact=False,first=str(error)[:180])


def reframe(world):
    import torch as t
    class Move(world.BASE):
        """Reassign real solver slots mid-PPO. Learner objects never leave their owners."""
        def __init__(self,n,cfg,mode):
            check(n==4096 and mode=="split","must use eight learners")
            super().__init__(n,cfg,"H")
            self.mode=mode
            self.pool={size:world.SharedStep(size*512,cfg,"split") for size in (4,8)}
            self.ids=t.arange(n,device="cuda").reshape(8,512)
            self.tick=0

        def execute(self,actions,bias,down,selection):
            # Rotate partners and alternate a single wide batch with two sequential halves.
            size=4 if (self.tick//8)%2 else 8
            self.tick+=1
            p=self.pool[size]
            out=[]
            for sub in self.ids.roll(self.tick%8,0).split(size):
                ids=sub.flatten()
                world.device.copy_state(self.st,p.st,ids)
                result=p.execute(*(x.index_select(0,ids) for x in (actions,bias,down,selection)))
                for k,v in self.st.items():
                    v.index_copy_(0,ids,p.st[k])
                self.u.index_copy_(0,ids,p.u)
                self.wrench.index_copy_(0,ids,p.wrench)
                self.wp.tr.index_copy_(1,ids,p.wp.tr)
                self.wp.xy.index_copy_(1,ids,p.wp.xy)
                if not out:
                    out=[x.new_empty(self.n) for x in result]
                for dst,v in zip(out,result):
                    dst.index_copy_(0,ids,v)
            self.wp.i+=10
            return tuple(out)
    return Move


def trial(root,name):
    from tools import rf_accel_train as worker
    cfg=load(root/"plan.json")
    check(cfg==plan(root),"pinned worker drift")
    spec=cfg["matrix"][name]
    check(load(root/"specs"/(name+".json"))==spec,"task drift")
    if spec["rearrange"]:
        # Preserve the original child constructor while patching the parent.
        from types import SimpleNamespace
        proxy=SimpleNamespace(BASE=worker.world.BASE,SharedStep=worker.world.SharedStep,device=worker.world.device)
        with patch.object(worker.world,"SharedStep",reframe(proxy)):
            worker.run(root,name,spec)
    else:
        worker.run(root,name,spec)


def success(path):
    while not path.exists() or not path.stat().st_size:
        time.sleep(15)
    check(path.read_text().strip()=="0","predecessor failed "+path.name)


def run(root):
    cfg=plan(root)
    bind(root/"plan.json",cfg)
    print("registered",digest(root/"plan.json"),len(cfg["order"]),flush=True)
    success(root/"logs/ppo1.rc")
    check(all(load(root/"results"/(k+".json"))["admissible"] for k in ("mixed4096","mixed512"))
          and load(root/"results/slots-1.json")["exact"],"physics identity")
    kernel=load(root/"results/kernels-4096.json")["summary"]["jt18"]
    check(kernel["admissible"] and kernel["median_saving_pct"]>0,"fusion evidence")
    smoke={k:compare(root,SMOKE[0],k) for k in SMOKE[1:]}
    bind(root/"results/smoke-audit.json",smoke)
    print("smoke",smoke,flush=True)
    check(smoke["sm-shared"]["exact"],"shared path drift")
    fusion=smoke["sm-fused"]["exact"]
    completed={}
    skipped={}
    for phase in ("layout","test1","test2"):
        if phase=="test1":
            print("waiting for joint20 closeout; no wall timeout",flush=True)
            success(root.parent/"joint20/logs/queue.rc")
            check((root.parent/"joint20/results/complete.json").is_file(),"missing prior receipt")
        for name in cfg["order"]:
            if not name.startswith(phase+"-"):continue
            spec=cfg["matrix"][name]
            if spec["kernel"]!="fixed" and not fusion:
                skipped[name]="earlier exact-state gate failed"
                continue
            bind(root/"specs"/(name+".json"),spec)
            final=root/"done"/(name+".json")
            if not final.exists():
                check(cfg==plan(root) and not (root/"run"/name).exists(),"input or partial run")
                log=root/"logs"/(name+".txt")
                start=time.monotonic()
                print(time.time(),"start",name,flush=True)
                with log.open("xb") as stream:
                    subprocess.run([sys.executable,"-B","-u",__file__,str(root),name],
                                   stdout=stream,stderr=subprocess.STDOUT,check=True)
                result=root/"results"/(name+".json")
                check(load(result)["spec"]==spec,"wrong output")
                save(final,dict(name=name,seconds=time.monotonic()-start,log=digest(log),report=digest(result)))
            completed[name]=load(final)
        group={k:v for k,v in completed.items() if k.startswith(phase+"-")}
        comparisons={}
        for k,base in (("shared","serial"),("fused","shared"),("move","shared"),("solo","shared"),
                       ("dense-fused","dense")):
            n=phase+"-"+k
            if n in group:
                comparisons[k]=compare(root,phase+"-"+base,n)
                if k.endswith("fused") and not comparisons[k]["exact"]:
                    fusion=False
        ratios={k:100*(1-group[phase+"-"+k]["seconds"]/group[phase+"-"+ref]["seconds"])
                for k,ref in (("shared","serial"),("fused","shared"),("dense-fused","dense"))
                if k in comparisons and comparisons[k]["exact"]}
        bind(root/"results"/(phase+"-audit.json"),dict(identities=comparisons,seconds=group,
             saving_pct=ratios,scope="process costs including audits, no policy qualification"))
        print("summary",phase,ratios,flush=True)
        check(all(row["exact"] for k,row in comparisons.items() if not k.endswith("fused")),"execution drift")
    bind(root/"results/complete.json",dict(plan=digest(root/"plan.json"),done=completed,skipped=skipped))
    print("complete",len(completed),flush=True)


if __name__=="__main__":
    check(os.environ.get("CODEX_HOOK")=="0" and not os.environ.get("W61_SLOTS") and __debug__,"scope")
    base=Path(sys.argv[1])
    if len(sys.argv)>2:
        trial(base,sys.argv[2])
    else:
        with (base/"logs/owner.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(base)
