"""D54 actual solver workload replay from the held-out budget maps, with lane isolation."""
import argparse
import hashlib
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_speed_trace import init,fit,gpu,Plant,Trace,t,wp,mw,bank,check,save,digest,load
from tools import rf_speed_budget as budget


def maps(root,u,wave,method="dynamic"):
    """Reconstruct identities, not just counts. Each bit stands for 32 benchmark slots."""
    base=root.parent/"behave18"
    panel=base/"bundles"/f"{wave}-probe{u}.zip"
    a=load(root/"budget/schedule.json")
    h=load(root/"budget/heads.json")
    check(a["heads"]==digest(root/"budget/heads.json") and h["program"]==digest(budget.__file__),"models")
    check(load(base/"checks"/f"{wave}-probe{u}.json")["archive"]==digest(panel),"panel")
    head=h["heads"]["L"+str(u)]
    group=[r for r in a["schedules"] if r["family"]=="L" and r["update"]==u and
           r["method"]==method and r["wave"]==wave]
    check(len(group)==8,"8 policies")
    masks=[]
    with zipfile.ZipFile(panel) as z:
        for r in group:
            name=f"shadow/{wave}-{u}/evidence/{r['seed']}-{u}-1.npz"
            with np.load(io.BytesIO(z.read(name)),allow_pickle=False) as f:
                mask=budget.decide(f["features"].astype(float),head,None if method=="dynamic" else 16).reshape(20,16)
                mask=np.repeat(mask,32,axis=1)
                check(mask.sum(1).tolist()==r["k512"],"private budget mismatch")
                masks.append(mask)
    return np.stack(masks,axis=1),[r["policy_id"] for r in group]


def work(mask,mode):
    # (active size, launch size) pairs. The single-policy reference never rounds to 512.
    n=mask.size
    if mode in ("fine","coarse"):return [(mode=="fine",n,n)]
    groups=mask if mode=="separate" else mask.reshape(1,-1)
    batches=[]
    for z in groups:
        for level,size in ((True,int(z.sum())),(False,int(z.size-z.sum()))):
            if size:
                width=((size+511)//512)*512 if mode=="padded" else size
                batches.append((level,size,width))
    return batches


class Pool:
    def __init__(self,cfg,widths):
        self.graphs={}
        for n in widths:
            sim=Plant(n,cfg)
            sim.wp=Trace(sim)
            with wp.ScopedCapture() as lo:
                for _ in range(5):mw.step(sim.model,sim.data)
            fields={k:wp.to_torch(getattr(sim.data,k)) for k in
                    ("qpos","qvel","qacc","qacc_warmstart","time","qfrc_constraint","solver_niter","nefc","overflow")}
            self.graphs[n]=(sim,lo.graph,fields)
        self.ids=t.arange(4096,device="cuda").reshape(8,512)
        self.flip=t.tensor([6,3,0,7,2,1,5,4],device="cuda")
        self.dest={k:v.new_empty((4096,*v.shape[1:])) for k,v in fields.items()}
        self.dest["xvel"]=t.empty((4096,2),device="cuda")
        self.dest["force"]=t.empty((4096,4),device="cuda")

    def execute(self,inputs,mask,mode,feedback):
        q,v,act,bias,down=inputs
        permutation=self.ids if mode!="permuted" else self.ids.index_select(0,self.flip)
        choices=mask if mode!="permuted" else mask.index_select(0,self.flip)
        if mode in ("fine","coarse"):
            batches=[(mode=="fine",self.ids.flatten())]
        else:
            cols=512 if mode=="separate" else 4096
            choices=choices.reshape(-1,cols)
            order=t.argsort(choices.int(),dim=1,descending=True,stable=True)
            ordered=permutation.reshape(-1,cols).gather(1,order)
            lengths=choices.sum(1).tolist()
            batches=[(fine,ids) for row,k in zip(ordered,lengths)
                     for fine,ids in ((True,row[:k]),(False,row[k:])) if ids.numel()]
        for fine,ids in batches:
            actual=len(ids)
            width=((actual+511)//512)*512 if mode=="padded" else actual
            sim,lo,fields=self.graphs[width]
            take=ids if width==actual else t.cat([ids,ids[:1].expand(width-actual)])
            sim.q.copy_(q.index_select(0,take))
            sim.v.copy_(v.index_select(0,take))
            for k in ("qacc","qacc_warmstart","time","overflow"):fields[k].zero_()
            a=act[0].index_select(0,take)
            nominal=sim.neutral+sim.scale*a
            nominal[:,::3]+=bias.index_select(0,take)[:,None]
            sim.u.copy_(nominal.clamp(sim.lo,sim.hi))
            sim.wrench[:,sim.body,2]=-down.index_select(0,take)
            sim.model.opt.timestep.fill_(.0002 if fine else .0004)
            for tick in range(feedback):
                sim.wp.capture_launch(sim.graph if fine else lo)
                j=(sim.wp.i-1)%10
                self.dest["xvel"][:,2*tick:2*tick+2].index_copy_(0,ids,sim.wp.xy[j,:actual])
                self.dest["force"][:,4*tick:4*tick+4].index_copy_(0,ids,sim.wp.tr[j,:actual])
            for k,vv in fields.items():self.dest[k].index_copy_(0,ids,vv[:actual])

    def resize(self,feedback):
        self.dest["xvel"]=t.empty((4096,2*feedback),device="cuda")
        self.dest["force"]=t.empty((4096,4*feedback),device="cuda")

    def check(self,feedback):
        check(all(bool(t.isfinite(v).all()) for v in self.dest.values()),"invalid state")
        check((self.dest["time"]-.002*feedback).abs().max().item()<.000001,"clock mismatch")
        return {k:hashlib.sha256(v.cpu().numpy().tobytes()).hexdigest() for k,v in self.dest.items()}


def run(root,u,wave,feedback,blocks,indices):
    base,cfg=init()
    masks,ids=maps(root,u,wave)
    types=["separate","shared","permuted","padded","fine","coarse"]
    sizes=sorted({width for i in indices for m in types for _,_,width in work(masks[i],m)})
    print("Go2",u,feedback,sizes,flush=True)
    start=time.monotonic()
    with fit.physics(gpu,base,"fixed") as hooks:
        pool=Pool(cfg,sizes)
    build=time.monotonic()-start
    pool.resize(feedback)
    print("capture",round(build,3),flush=True)
    records=[]
    for i in indices:
        mask=t.as_tensor(masks[i],device="cuda")
        inputs=bank(4096,809001+i,1)
        sample={}
        for mode in types:
            pool.execute(inputs,mask,mode,feedback)
            wp.synchronize()
            fields=pool.check(feedback)
            bins=work(masks[i],mode)
            sample[mode]=dict(fields=fields,groups=len(bins),nominal=sum((10 if h else 5)*n*feedback for h,n,_ in bins),
                executed=sum((10 if h else 5)*w*feedback for h,_,w in bins),
                warnings=int(pool.dest["overflow"].ne(0).sum()),ms=[])
        for name in ("shared","permuted","padded"):
            check(sample[name]["fields"]==sample["separate"]["fields"],f"state mismatch {i} {name}")
        for b in range(blocks):
            rotation=(i+b//2)%len(types)
            order=types[rotation:]+types[:rotation]
            if b%2:order.reverse()
            for mode in order:
                wp.synchronize()
                tic=time.perf_counter_ns()
                pool.execute(inputs,mask,mode,feedback)
                wp.synchronize()
                sample[mode]["ms"].append((time.perf_counter_ns()-tic)/1.e6)
                check(pool.check(feedback)==sample[mode]["fields"],"repeat drift")
        records.append(dict(index=i,counts=masks[i].sum(1).tolist(),data=sample))
        print(i,int(masks[i].sum()),[round(float(np.median(sample[k]["ms"])),2) for k in types],flush=True)
        time.sleep(.2)
    costs={m:sum(np.median(r["data"][m]["ms"]) for r in records) for m in types}
    return dict(update=u,wave=wave,ids=ids,feedback=feedback,blocks=blocks,indices=indices,
                build_s=build,records=records,ms=costs,widths=sizes,source=digest(__file__),
                quotas=digest(root/"budget/schedule.json"),panel=digest(ROOT/"assets/panels/sensitivity_sync.npz"),
                hooks=hooks,scope="open-loop independent samples; k16 scaled x32; GPU sorting/host counts, movement, physics, force readouts and scatter included; offline risk inference excluded")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("u",type=int)
    p.add_argument("--wave",default="c02-high");p.add_argument("--feedback",type=int,choices=[1,10],default=1)
    p.add_argument("--blocks",type=int,default=2);p.add_argument("--indices",type=int,nargs="+",default=list(range(20)))
    p.add_argument("--label",default="pool")
    args=p.parse_args()
    dest=args.root/"results"/f"{args.label}-{args.wave}-{args.u}-{args.feedback}.json"
    check(not dest.exists(),"exists")
    save(dest,run(args.root,args.u,args.wave,args.feedback,args.blocks,args.indices))
