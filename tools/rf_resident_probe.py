"""A single immediate check at an existing V3 membership change. No job scheduler."""
from pathlib import Path
import os
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_resident_pool as engine,rf_resident_replay as replay
from tools.rf_speed_trace import t,init,fit,gpu,wp,check,save,load,digest
from tools.rf_fuse_queue import gpu_set
from tools.rf_fuse_probe import equal
from tools.rf_accel_probe import observe
from robofidelity import deep21,resident22,roster21

SNAP="9b387afcf1dd06cad13293c0cb309611812e98d7612959e424274cee0060e759"


def restore(root):
    old=root.parent/"blend21"
    f=old/"pool/pool-resume/handoff.pt"
    ref=old/"results/pool-resume.json"
    proof=load(old/"results/pool-audit.json")
    check(digest(f)==SNAP and proof["exact"] and proof["files"]["pool-resume"]==digest(ref),"input")
    data=load(ref)
    check(data["source"]==digest(engine.old.__file__) and data["previous"]["sha"]==SNAP,"old version")
    replay.canonical(data["records"],correct=True)
    restored=t.load(f,map_location="cpu",weights_only=True)
    pool=roster21.Pool(roster21.requests(data["first"],1,True),policy="group")
    pool.restore(restored["history"])
    check(len(pool.history)==1 and len(restored["clients"])==6,"membership")
    physical=resident22.place(pool.history[0],pool.admit())
    check(pool.admit()==data["history"][1] and
          sum(pool.tasks[s].quota for s in physical)==1920,"budget")
    for s,state in restored["clients"].items():
        frozen=data["records"][str(s)][0]["state"]
        check(set(state)==set(frozen) and s in physical,"continuation keys")
        for k,v in state.items():check(engine.old.fingerprint(v)==frozen[k],"snapshot "+k)
    return pool,physical,restored["clients"],data


def pair(sim,clients):
    """Compare both CUDA entry points with the very same graphs and private actions."""
    with t.no_grad():
        actions=tuple(t.cat(z) for z in zip(*(c.proposal for c in clients),strict=True))
        masks=t.stack([c.choose() for c in clients])
        counts=tuple(c.quota for c in clients)
        check(tuple(masks.sum(1).tolist())==counts,"counts")
        sim.bind_quotas(counts)
        sim.prepare_path(1920,"native")
        choice=masks.flatten()
        fn=sim.run
        original={k:wp.to_torch(getattr(sim.data,k)) for k in engine.old.CARRY}
        snapshot={k:v.clone() for k,v in original.items()}
        outputs=[]
        for run in (sim.io.lib.blend_submit,fn):
            for k,v in original.items():v.copy_(snapshot[k])
            sim.run=run
            output=observe(sim,sim.execute(*actions,choice))
            outputs.append({k:v.clone() for k,v in output.items()})
        diff=equal(*outputs)
        check(not outputs[0]["invalid"].any(),"invalid control")
        return dict(quotas=counts,fields=sorted(outputs[0]),mismatch=diff,exact=not diff,
                    mask=engine.old.fingerprint(choice),outputs=[engine.old.fingerprint(z) for z in outputs])


def run(root,label,mode):
    check(mode in ("host","pair","barrier"),"scope")
    start=time.time()
    pool,physical,restored,ref=restore(root)
    print("validated",SNAP,physical,flush=True)
    if mode=="host":return
    check(len(list((root.parent/"fuse20/done").glob("s?-*.json")))==38,"fifth still training")
    dest=root/"results"/(label+".json")
    check(not dest.exists() and label in ("transition","paired"),"single run")
    path=root/"pool"/label
    path.mkdir(parents=True)
    before=gpu_set()
    begin=time.time()
    base,cfg=init()
    src=digest(engine.__file__)
    slab=engine.AuditSlab()
    with fit.physics(gpu,base,"fixed") as counts,deep21.install("roundjt") as detail:
        sim=engine.lanes.implementation(root,"native")(4096,cfg,"split")
        ts=time.monotonic()
        clients=[engine.Resident(pool.tasks[s],sim,cfg,path,src,restored.get(s),i) for i,s in enumerate(physical)]
        check(all(c.local==pool.done[c.seed] for c in clients),"restoration")
        if mode=="barrier":
            k=engine.block(sim,clients,slab)
            pool.commit(pool.admit())
            check(k==1920 and slab.transfers==9,"action clocks")
            wp.synchronize()
            charged=time.monotonic()-ts
            missing=[]
            records={}
            for c in clients:
                key=str(c.seed)
                check(c.local==pool.done[c.seed],"PPO clock")
                expect=ref["records"][key][c.local-1]
                received=records[key]=c.record
                if expect!=received:
                    missing.append(dict(seed=c.seed,update=c.local,keys=[j for j in expect if expect[j]!=received[j]],
                        state=[j for j in expect["state"] if expect["state"][j]!=received["state"][j]],
                        log=[j for j in expect["fields"] if expect["fields"][j]!=received["fields"][j]]))
            outcome=dict(records=records,exact=not missing,mismatch=missing,wall_s=charged,decisions=8*512*32,
                         historical_s=ref["timing"][1]["wall_s"],frame_transfers=slab.transfers)
        else:outcome=pair(sim,clients)
        sim.verify()
        for c in clients:c.lane.close()
    end=time.time()
    save(dest,dict(mode=mode,source=digest(__file__),pool=src,program=digest(engine.lanes.__file__),
         binary=digest(root/"lib/pack.so"),snapshot=SNAP,slots=physical,logical=ref["history"][1],
         restored=sorted(restored),start=start,device_start=begin,end=end,other_before=len(before),
         other_after=len(set(gpu_set())-{os.getpid()}),solver=detail,physics=counts,**outcome,
         scope="One membership transition only. Co-tenancy and different times exclude speed inference."))
    check(outcome["exact"],"first disagreement recorded")
    print("verified",mode,round(end-begin,3),flush=True)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0","standalone")
    t.set_num_threads(1)
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
